from __future__ import annotations

from datetime import datetime, timezone

from hl_quant import cross_dex_scanner as cds
from hl_quant.alpha.carry.spot_perp.models import SpotPerpOpportunity
from hl_quant.alpha.carry.spot_perp.sizing import (
    _is_khype_loop_eligible,
    _is_liquid_pair,
    _resolve_spot_collateral_apr_pct,
    compute_spot_perp_locked_roe_hurdle_apr,
    loop_collateral_token,
    portfolio_margin_haircut,
    resolve_tier_perp_leverage,
)
from hl_quant.apps.spot_perp.allocation import size_and_verify_borrow
from hl_quant.apps.spot_perp.budget import EntryBudget
from hl_quant.apps.spot_perp.context import SpotMarket, SpotSources, SpotTick
from hl_quant.apps.spot_perp.eligibility import price_candidate
from hl_quant.apps.spot_perp.fills import open_position
from hl_quant.apps.spot_perp.funding import fetch_7d_funding_stability, fetch_funding_history_rates
from hl_quant.apps.spot_perp.market import load_local_boros_fixed_rates
from hl_quant.apps.spot_perp.valuation import SpotBook
from hl_quant.hl_telemetry_diagnostics import record_gate_rejection
from hl_quant.persistence_clock import streak_count


def allocate_entries(
    *,
    closed_this_tick: set[str],
    tick: SpotTick,
    sources: SpotSources,
    market: SpotMarket,
    book: SpotBook,
    budget: EntryBudget,
) -> None:
    if not book.nav_guard_triggered and not tick.entries_halted:
        base_target_hlp = budget.cur_equity * min(tick.cfg.hlp_reserve_share, tick.cfg.max_hlp_reserve_share)
        if not tick.cfg.enable_idle_hlp_sweep:
            # Standard fixed-share HLP reserve (10% target with 2% deadband)
            if abs(book.hlp_usd - base_target_hlp) / max(budget.cur_equity, 1.0) > 0.02:
                delta_hlp = base_target_hlp - book.hlp_usd
                if delta_hlp > 0 and book.free_cash - delta_hlp >= budget.min_free_cash:
                    book.hlp_usd = round(book.hlp_usd + delta_hlp, 4)
                    book.free_cash = round(book.free_cash - delta_hlp, 4)
                elif delta_hlp < 0:
                    book.hlp_usd = round(book.hlp_usd + delta_hlp, 4)
                    book.free_cash = round(book.free_cash - delta_hlp, 4)
        else:
            # Release swept HLP cash down toward base_target_hlp if new qualifying entries or hot buffer need USDC
            std_roe_floor = (
                max(book.hlp_apr, market.tier0_apr_eff) + tick.cfg.min_roe_excess_over_reserve_apr_pct
                if tick.cfg.min_roe_excess_over_reserve_apr_pct > 0.0
                else float("-inf")
            )
            pm_buf_share_q = max(0.02, min(0.50, float(tick.cfg.portfolio_margin_buffer_share)))

            def _opp_qualifies_for_hlp_release(o: SpotPerpOpportunity) -> bool:
                o_streak = streak_count(budget.clean_streaks.get(o.base_symbol))
                o_bluechip_starter = (
                    tick.cfg.enable_bluechip_soft_starter
                    and tick.cfg.use_tier_based_leverage
                    and o.direction == "forward"
                    and not o.is_proxy_hedge
                    and not o.only_isolated
                    and _is_liquid_pair(o.base_symbol, tick.cfg)
                    and o_streak >= 1
                    and o.funding_apr_pct >= tick.cfg.entry_apr_pct
                    and o.mark_basis_bps >= 0.0
                )
                if (
                    not o.eligible
                    or o.base_symbol in book.positions
                    or o.base_symbol in closed_this_tick
                    or (o_streak < tick.cfg.min_clean_streak and not o_bluechip_starter)
                ):
                    return False
                is_sq_o = o.base_symbol.upper() in tick.squeeze_coins
                use_pm_o = bool(
                    tick.cfg.enable_portfolio_margin
                    and portfolio_margin_haircut(o.spot_token, tick.cfg) is not None
                    and o.direction != "reverse"
                    and not o.only_isolated
                    and not o.is_proxy_hedge
                    and not is_sq_o
                )
                o_cap_eff = o.capital_efficiency_pct / 100.0 if o.capital_efficiency_pct > 0 else 0.0
                if use_pm_o:
                    cap_eff_o = 1.0 / (1.0 + pm_buf_share_q)
                elif is_sq_o:
                    eff_lev_o = min(
                        resolve_tier_perp_leverage(
                            o.asset_tier, tick.cfg, max_leverage=o.max_leverage, base_symbol=o.base_symbol
                        ),
                        1.25,
                    )
                    cap_eff_o = eff_lev_o / (eff_lev_o + 1.0)
                else:
                    cap_eff_o = o_cap_eff
                eff_opp_apr = (o.net_deposit_apr_pct / o_cap_eff) if o_cap_eff > 0 else 0.0
                use_loop_o = _is_khype_loop_eligible(
                    o.base_symbol,
                    o.spot_token,
                    tick.cfg,
                    direction=o.direction,
                    use_portfolio_margin=use_pm_o,
                    only_isolated=o.only_isolated,
                    is_proxy_hedge=o.is_proxy_hedge,
                )
                col_apr_o = _resolve_spot_collateral_apr_pct(
                    o.base_symbol,
                    loop_collateral_token(o.spot_token, khype_loop=use_loop_o),
                    market.ys_inputs,
                    tick.cfg,
                    direction=o.direction,
                )
                base_roe_o = eff_opp_apr * cap_eff_o if (use_pm_o or is_sq_o) else o.net_deposit_apr_pct
                expected_roe_o = base_roe_o + col_apr_o * cap_eff_o
                if tick.cfg.require_capital_adjusted_hurdle:
                    est_ow_bps_o = (
                        float(o.alo_effective_cost_bps)
                        if (tick.cfg.use_alo_maker_execution and o.alo_effective_cost_bps is not None)
                        else (
                            tick.cfg.one_way_fee_bps
                            + (float(o.entry_l2_slip_bps) if o.entry_l2_slip_bps is not None else 3.0)
                        )
                    )
                    rt_bps_o = 2.0 * est_ow_bps_o
                    dir_mark_o = -o.mark_basis_bps if o.direction == "reverse" else o.mark_basis_bps
                    cred_basis_o = (
                        cds.credited_entry_basis_bps(o.exec_basis_bps, dir_mark_o)
                        if o.exec_basis_bps is not None
                        else None
                    )
                    basis_ft_o = (
                        tick.cfg.positive_basis_fast_track_cover_ratio > 0.0
                        and not o.is_proxy_hedge
                        and eff_opp_apr >= 0.0
                        and cred_basis_o is not None
                        and cred_basis_o >= tick.cfg.positive_basis_fast_track_cover_ratio * max(rt_bps_o, 1.0)
                    )
                    amortized_rt_o = (
                        (rt_bps_o / 100.0) * (365.0 / max(float(tick.cfg.hurdle_amortization_days), 1.0)) * cap_eff_o
                    )
                    bench_apr_o = max(
                        float(market.tier0_apr_eff),
                        float(market.yield_stack_apr_eff),
                        float(book.hlp_apr)
                        if (tick.cfg.require_hlp_hurdle and tick.cfg.include_hlp_in_capital_hurdle)
                        else 0.0,
                    )
                    cap_hurdle_o = bench_apr_o + amortized_rt_o
                    if not basis_ft_o and expected_roe_o <= cap_hurdle_o:
                        return False
                if expected_roe_o < budget.hurdle_apr and not (
                    tick.cfg.positive_basis_fast_track_cover_ratio > 0.0
                    and o.exec_basis_bps is not None
                    and o.exec_basis_bps >= tick.cfg.positive_basis_fast_track_cover_ratio * 10.0
                ):
                    return False
                if tick.cfg.min_roe_excess_over_reserve_apr_pct > 0.0 and expected_roe_o <= std_roe_floor:
                    return False
                return True

            qual_cnt = sum(1 for o in market.scan.opportunities if _opp_qualifies_for_hlp_release(o))
            hot_buf_pre = budget.cur_equity * max(tick.cfg.min_cash_buffer_share, tick.cfg.idle_sweep_hot_cash_share)
            needed_cash = (
                hot_buf_pre + min(max(0, tick.cfg.max_slots - len(book.positions)), qual_cnt) * tick.cfg.slot_equity_usd
            )
            if book.free_cash < needed_cash and book.hlp_usd > base_target_hlp:
                release = min(book.hlp_usd - base_target_hlp, needed_cash - book.free_cash)
                if release > 0:
                    book.hlp_usd = round(book.hlp_usd - release, 4)
                    book.free_cash = round(book.free_cash + release, 4)

        stability_cache: dict[str, tuple[float, float] | None] = {}
        eff_boros_open = (
            sources.boros_rates
            if sources.boros_rates is not None
            else (
                load_local_boros_fixed_rates(market.eff_data_root, now_ms=tick.ts_ms)
                if tick.cfg.enable_boros_fixed_lock
                else {}
            )
        )

        dt_utc_now = datetime.fromtimestamp(tick.ts_ms / 1000.0, tz=timezone.utc)
        settlement_window_ok = (not tick.cfg.enforce_settlement_window) or (dt_utc_now.minute > 10)
        sp_blacklist = {str(c).strip().upper() for c in tick.cfg.blacklisted_coins if str(c).strip()}
        for opp in [] if (tick.exit_only or not settlement_window_ok) else market.scan.opportunities:
            if len(book.positions) >= tick.cfg.max_slots:
                break
            terms = price_candidate(
                closed_this_tick=closed_this_tick,
                sp_blacklist=sp_blacklist,
                opp=opp,
                tick=tick,
                sources=sources,
                market=market,
                book=book,
                budget=budget,
            )
            if terms is None:
                continue
            req_nominal_funding: float | None = None
            cap_hurdle_floor: float | None = None
            if tick.cfg.use_24h_ewma_roe_hurdle and tick.cfg.require_capital_adjusted_hurdle:
                eff_hlp_sweep_ceiling = min(
                    max(0.0, float(tick.cfg.max_hlp_reserve_share)),
                    max(
                        max(0.0, float(tick.cfg.hlp_reserve_share)),
                        max(0.0, float(tick.cfg.idle_sweep_max_hlp_share))
                        if tick.cfg.enable_idle_hlp_sweep
                        else float(tick.cfg.max_hlp_reserve_share),
                    ),
                )
                hlp_cap_saturated = budget.cur_equity > 0.0 and (
                    eff_hlp_sweep_ceiling <= 1e-6
                    or (
                        tick.cfg.max_hlp_reserve_share > 0.0
                        and book.hlp_usd >= budget.cur_equity * eff_hlp_sweep_ceiling * 0.98
                    )
                )
                eff_hlp_hurdle_apr = (
                    float(book.hlp_apr) if (tick.cfg.require_hlp_hurdle and not hlp_cap_saturated) else 0.0
                )
                req_locked_roe, req_nominal_funding = compute_spot_perp_locked_roe_hurdle_apr(
                    tier0_apr_pct=float(market.tier0_apr_eff),
                    hlp_apr_pct=eff_hlp_hurdle_apr,
                    rt_cost_bps=terms.rt_cost_bps_hurdle,
                    capital_lock_multiplier=terms.cap_lock_mult_open,
                    amort_days=float(tick.cfg.hurdle_amortization_days),
                    buffer_apr_pct=float(tick.cfg.locked_roe_buffer_apr_pct),
                    net_collateral_yield_apr_pct=terms.net_col_yield_on_notional,
                )
                if terms.hurdle_nominal_apr_open < req_nominal_funding:
                    record_gate_rejection(
                        tick.state,
                        ts_ms=tick.ts_ms,
                        symbol=opp.base_symbol,
                        venue="hyperliquid",
                        apr_pct=terms.expected_roe,
                        reason="roe_hurdle",
                        detail=(
                            f"ewma24={terms.hurdle_nominal_apr_open:.2f}%<req_nom={req_nominal_funding:.2f}%"
                            f"(roe={terms.expected_roe:.2f}%<req_roe={req_locked_roe:.2f}%,mult={terms.cap_lock_mult_open:.2f}x)"
                        ),
                        direction=opp.direction,
                        borrow_apr_pct=opp.borrow_apr_pct,
                    )
                    continue
            elif tick.cfg.require_capital_adjusted_hurdle and not terms.basis_fast_track_open:
                amortized_rt_cost = (
                    (terms.rt_cost_bps_hurdle / 100.0)
                    * (365.0 / max(float(tick.cfg.hurdle_amortization_days), 1.0))
                    * terms.eff_cap_eff_open
                )
                reserve_bench_open = max(
                    float(market.tier0_apr_eff),
                    float(market.yield_stack_apr_eff),
                    float(book.hlp_apr)
                    if (tick.cfg.require_hlp_hurdle and tick.cfg.include_hlp_in_capital_hurdle)
                    else 0.0,
                )
                cap_hurdle_floor = reserve_bench_open + amortized_rt_cost
                if terms.expected_roe <= cap_hurdle_floor:
                    record_gate_rejection(
                        tick.state,
                        ts_ms=tick.ts_ms,
                        symbol=opp.base_symbol,
                        venue="hyperliquid",
                        apr_pct=terms.expected_roe,
                        reason="roe_hurdle",
                        detail=f"roe={terms.expected_roe:.2f}%<=cap_hurdle={cap_hurdle_floor:.2f}%",
                        direction=opp.direction,
                        borrow_apr_pct=opp.borrow_apr_pct,
                    )
                    continue

            passed_exact_locked_roe_hurdle = bool(
                tick.cfg.use_24h_ewma_roe_hurdle and tick.cfg.require_capital_adjusted_hurdle
            )
            needs_overflow_bypass = (
                (not passed_exact_locked_roe_hurdle)
                and (terms.expected_roe < budget.hurdle_apr)
                and not terms.basis_fast_track_open
            )
            if (
                not passed_exact_locked_roe_hurdle
                and not needs_overflow_bypass
                and not terms.basis_fast_track_open
                and tick.cfg.min_roe_excess_over_reserve_apr_pct > 0.0
                and terms.expected_roe
                <= max(book.hlp_apr, market.tier0_apr_eff) + tick.cfg.min_roe_excess_over_reserve_apr_pct
            ):
                needs_overflow_bypass = True

            overflow_only_cap: float | None = None
            is_core_pair = opp.base_symbol.upper() in {"BTC", "ETH"} or opp.spot_token.upper() in {"UBTC", "UETH"}
            if needs_overflow_bypass:
                if tick.cfg.use_24h_ewma_roe_hurdle and tick.cfg.require_capital_adjusted_hurdle:
                    record_gate_rejection(
                        tick.state,
                        ts_ms=tick.ts_ms,
                        symbol=opp.base_symbol,
                        venue="hyperliquid",
                        apr_pct=terms.expected_roe,
                        reason="roe_hurdle",
                        detail=f"roe={terms.expected_roe:.2f}%<hurdle_no_overflow_bypass",
                        direction=opp.direction,
                        borrow_apr_pct=opp.borrow_apr_pct,
                    )
                    continue
                if (
                    tick.cfg.min_roe_excess_over_reserve_apr_pct > 0.0
                    and terms.expected_roe <= market.tier0_apr_eff + 1.0
                ):
                    record_gate_rejection(
                        tick.state,
                        ts_ms=tick.ts_ms,
                        symbol=opp.base_symbol,
                        venue="hyperliquid",
                        apr_pct=terms.expected_roe,
                        reason="roe_hurdle",
                        detail=f"net={terms.expected_roe:.1f}%<=floor={market.tier0_apr_eff + 1.0:.1f}%",
                        direction=opp.direction,
                        borrow_apr_pct=opp.borrow_apr_pct,
                    )
                    continue
                # When idle HLP sweep is enabled and HLP reserve capacity is already saturated,
                # excess cash above (hot_buffer + remaining_hlp_room) earns 0.0% — deploy that
                # overflow into eligible positive-carry slots without pulling capital out of HLP.
                # Core pairs (BTC, ETH, UBTC/BTC, UETH/ETH) may deploy excess free_cash above min_cash_buffer_share.
                if tick.cfg.enable_idle_hlp_sweep and tick.cfg.require_hlp_hurdle:
                    buf_share = (
                        tick.cfg.min_cash_buffer_share
                        if is_core_pair
                        else max(tick.cfg.min_cash_buffer_share, tick.cfg.idle_sweep_hot_cash_share)
                    )
                    hot_buf_cur = budget.cur_equity * buf_share
                    max_hlp_cur = budget.cur_equity * max(tick.cfg.hlp_reserve_share, tick.cfg.idle_sweep_max_hlp_share)
                    rem_hlp_room = max(0.0, max_hlp_cur - book.hlp_usd)
                    overflow_cash = max(0.0, (book.free_cash - hot_buf_cur) - rem_hlp_room)
                    if overflow_cash < terms.slot_eq * 0.5:
                        continue
                    overflow_only_cap = overflow_cash
                elif is_core_pair and tick.cfg.require_hlp_hurdle:
                    overflow_cash = max(0.0, book.free_cash - budget.min_free_cash)
                    if overflow_cash < terms.slot_eq * 0.5:
                        continue
                    overflow_only_cap = overflow_cash
                else:
                    record_gate_rejection(
                        tick.state,
                        ts_ms=tick.ts_ms,
                        symbol=opp.base_symbol,
                        venue="hyperliquid",
                        apr_pct=terms.expected_roe,
                        reason="roe_hurdle",
                        detail=f"net={terms.expected_roe:.1f}%<hurdle={budget.hurdle_apr:.1f}%",
                        direction=opp.direction,
                        borrow_apr_pct=opp.borrow_apr_pct,
                    )
                    continue

            regime_shift_24h_starter = False
            if tick.cfg.require_7d_funding_stability and sources.http_client is not None:
                if opp.base_symbol not in stability_cache:
                    cached_fh = market.fh_cache.get(opp.base_symbol)
                    if cached_fh is None:
                        cached_fh = fetch_funding_history_rates(
                            sources.http_client, opp.base_symbol, tick.ts_ms, info_url=sources.info_url
                        )
                        market.fh_cache[opp.base_symbol] = cached_fh
                    stability_cache[opp.base_symbol] = fetch_7d_funding_stability(
                        sources.http_client,
                        opp.base_symbol,
                        tick.ts_ms,
                        info_url=sources.info_url,
                        cached_rates=cached_fh,
                    )
                stab = stability_cache[opp.base_symbol]
                if stab is not None:
                    med_7d, pos_7d = stab
                    recent_fh = market.fh_cache.get(opp.base_symbol) or []
                    recent_24 = recent_fh[-24:] if len(recent_fh) >= 12 else []
                    if opp.direction == "reverse":
                        fails_7d = (-med_7d) < tick.cfg.min_7d_median_apr_pct or (
                            100.0 - pos_7d
                        ) < tick.cfg.min_7d_positive_share_pct
                        if fails_7d:
                            neg_24_pct = (
                                (sum(1 for r_v in recent_24 if float(r_v) < 0.0) / len(recent_24) * 100.0)
                                if recent_24
                                else 0.0
                            )
                            if (
                                tick.cfg.enable_24h_regime_shift_persistence_starter
                                and terms.cur_sp_streak >= max(2, int(tick.cfg.min_clean_streak))
                                and neg_24_pct >= 75.0
                                and terms.ewma24_dir_open >= max(12.0, float(tick.cfg.entry_apr_pct) * 1.15)
                            ):
                                regime_shift_24h_starter = True
                            else:
                                record_gate_rejection(
                                    tick.state,
                                    ts_ms=tick.ts_ms,
                                    symbol=opp.base_symbol,
                                    venue="hyperliquid",
                                    apr_pct=terms.opp_total_net_apr,
                                    reason="persistence",
                                    detail="7d_stability_rev",
                                    direction=opp.direction,
                                    borrow_apr_pct=opp.borrow_apr_pct,
                                )
                                continue
                    elif med_7d < tick.cfg.min_7d_median_apr_pct or pos_7d < tick.cfg.min_7d_positive_share_pct:
                        pos_24_pct = (
                            (sum(1 for r_v in recent_24 if float(r_v) > 0.0) / len(recent_24) * 100.0)
                            if recent_24
                            else 0.0
                        )
                        if (
                            tick.cfg.enable_24h_regime_shift_persistence_starter
                            and terms.cur_sp_streak >= max(2, int(tick.cfg.min_clean_streak))
                            and pos_24_pct >= 75.0
                            and terms.ewma24_dir_open >= max(12.0, float(tick.cfg.entry_apr_pct) * 1.15)
                        ):
                            regime_shift_24h_starter = True
                        else:
                            record_gate_rejection(
                                tick.state,
                                ts_ms=tick.ts_ms,
                                symbol=opp.base_symbol,
                                venue="hyperliquid",
                                apr_pct=terms.opp_total_net_apr,
                                reason="persistence",
                                detail="7d_stability",
                                direction=opp.direction,
                                borrow_apr_pct=opp.borrow_apr_pct,
                            )
                            continue
            if regime_shift_24h_starter:
                terms.slot_eq *= 0.50

            available_to_deploy = max(0.0, book.free_cash - budget.min_free_cash)
            if overflow_only_cap is not None:
                available_to_deploy = min(available_to_deploy, overflow_only_cap)
            if available_to_deploy < terms.slot_eq * 0.5:
                if overflow_only_cap is not None:
                    continue
                break
            allocation = size_and_verify_borrow(
                opp=opp,
                available_to_deploy=available_to_deploy,
                tick=tick,
                sources=sources,
                market=market,
                book=book,
                budget=budget,
                terms=terms,
                overflow_only_cap=overflow_only_cap,
                req_nominal_funding=req_nominal_funding,
                cap_hurdle_floor=cap_hurdle_floor,
            )
            if allocation is None:
                continue
            open_position(
                eff_boros_open=eff_boros_open,
                opp=opp,
                tick=tick,
                sources=sources,
                market=market,
                book=book,
                budget=budget,
                terms=terms,
                allocation=allocation,
            )
