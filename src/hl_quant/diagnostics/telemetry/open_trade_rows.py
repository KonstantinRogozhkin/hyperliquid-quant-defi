"""Open-position trade row extraction and payback helpers for telemetry diagnostics."""

from __future__ import annotations

from typing import Any

from hl_quant.diagnostics.telemetry._shared import (
    _clean_str,
    _f,
    _first_opt_f,
    _fmt_utc,
    _fmt_utc_or_norm,
    _opt_f,
    make_trade_id,
)
from hl_quant.domain.strategy_registry import xsec_engine_ids
from hl_quant.diagnostics.standards import open_trade_id_pair
from hl_quant.hl_diagnostics_doctor import canonical_strategy_id, compute_capital_efficiency, strategy_mode


def _entry_payback_hours(*values: Any) -> float | None:
    # Missing horizons in legacy position snapshots may have been filled with zero.
    return next((v for v in map(_opt_f, values) if v is not None and v > 0), None)


def _compute_min_payback_hours(notional: float, rt_cost_usd: float, entry_apr_pct: float | None) -> float | None:
    if notional <= 0.0 or rt_cost_usd <= 0.0 or entry_apr_pct is None or entry_apr_pct <= 0.0:
        return None
    hourly_earn = notional * (entry_apr_pct / 100.0) / 8760.0
    if hourly_earn <= 0.0:
        return None
    return round(rt_cost_usd / hourly_earn, 2)


def _open_trade_rows(
    strategy: str, st: dict[str, Any], tier0_apr: float, history: Any
) -> list[dict[str, Any]]:
    canon_sid = canonical_strategy_id(strategy)
    partials_by_key: dict[str, dict[str, Any]] = history.partials_by_key
    s_mode = strategy_mode(strategy)
    st_sha = _clean_str(st.get("build_sha"), default="") or None
    st_cfg_hash = _clean_str(st.get("config_hash"), default="") or None
    xsec_ids = xsec_engine_ids()

    open_rows: list[dict[str, Any]] = []
    pos_books: list[tuple[dict[str, Any] | None, str | None]] = [(st.get("positions"), None)]
    if strategy == "micro_alpha_paper":
        pos_books.append((st.get("settlement_positions"), "settlement_00"))
    for raw_positions, book_sleeve in pos_books:
        if not isinstance(raw_positions, dict):
            continue
        for key, pos in raw_positions.items():
            if not isinstance(pos, dict):
                continue
            locked_apr = _opt_f(pos.get("boros_locked_apr_pct")) if pos.get("rate_mode") == "boros_fixed" else None
            if locked_apr is not None:
                # The funding leg is swapped: the pair earns the fixed rate, on capital that includes the Boros margin.
                margin_with_boros = _f(pos.get("margin_locked_usd"), _f(pos.get("perp_margin_usd"))) + _f(pos.get("boros_margin_usd"))
                pos = {**pos, "live_funding_apr_pct": locked_apr, "margin_locked_usd": margin_with_boros}
            pair = str(pos.get("pair") or pos.get("symbol") or pos.get("coin") or key)
            sleeve_tag = str(pos.get("sleeve") or book_sleeve or ("h2_bounce" if strategy == "micro_alpha_paper" else ""))
            if strategy == "listing_short_paper":
                legs = [f"SHORT {pair}", "LONG BTC (1.5x)"]
            else:
                legs = [f"{pair}:{sleeve_tag}"] if sleeve_tag else [pair]
            open_ms = int(_f(pos.get("opened_ms") or pos.get("settle_hour_ms") or pos.get("entry_ms")))
            raw_ntl = pos.get("notional_usd") or pos.get("leg_notional_usd") or pos.get("hl_notional_usd")
            if not raw_ntl and strategy == "spot_perp_paper":
                raw_ntl = pos.get("perp_notional_usd") or pos.get("spot_notional_usd")
            elif not raw_ntl and strategy == "stat_arb_paper":
                na = _f(pos.get("notional_a_usd"))
                nb = _f(pos.get("notional_b_usd"))
                if na > 0.0 or nb > 0.0:
                    raw_ntl = 0.5 * (na + nb)
            notional = abs(_f(raw_ntl))
            entry_spr = _first_opt_f(
                pos.get("entry_spread_apr_pct"),
                pos.get("entry_funding_apr_pct"),
                pos.get("entry_fixed_apr_pct"),
                pos.get("entry_apr_pct"),
            )
            avg_spr = _first_opt_f(pos.get("live_spread_apr_pct"), pos.get("live_funding_apr_pct"))
            is_long_settle_open = (
                strategy == "micro_alpha_paper"
                and sleeve_tag.startswith("settlement")
                and str(pos.get("side") or "").strip().lower() == "long"
            )
            if is_long_settle_open:
                # Long :00 settlement positions receive negative funding; orient APR in receiver direction.
                if entry_spr is not None and pos.get("entry_spread_apr_pct") is None and entry_spr < 0.0:
                    entry_spr = -entry_spr
                if avg_spr is not None and pos.get("live_spread_apr_pct") is None and avg_spr < 0.0:
                    avg_spr = -avg_spr
            spot_l = max(0.0, _f(pos.get("spot_notional_usd")))
            marg_l = max(0.0, _f(pos.get("margin_locked_usd"), _f(pos.get("perp_margin_usd"))))
            has_funding_apr = avg_spr is not None or entry_spr is not None
            cap_eff = (
                compute_capital_efficiency(
                    notional_usd=notional,
                    locked_spot_usd=spot_l,
                    locked_margin_usd=marg_l,
                    nominal_apr_pct=_f(avg_spr if avg_spr is not None else entry_spr),
                    benchmark_tier0_apr_pct=tier0_apr,
                )
                if (notional > 0.0 and has_funding_apr)
                else None
            )
            open_event_timing: dict[str, Any] | None = None
            if strategy == "micro_alpha_paper" and sleeve_tag.startswith("settlement"):
                o_target = pos.get("target_event_ts") or _fmt_utc(int(_f(pos.get("settlement_hour_ms") or pos.get("settle_hour_ms"))))
                o_lag = _opt_f(pos.get("opened_lag_sec"))
                # A settlement target can identify a legacy row but cannot prove its fill time.
                observed_ms = int(_f(pos.get("opened_ms") or pos.get("entry_ms")))
                if o_lag is None and observed_ms > 0:
                    s_h_ms = int(_f(pos.get("settlement_hour_ms") or pos.get("settle_hour_ms")))
                    if s_h_ms > 0:
                        o_lag = round((observed_ms - s_h_ms) / 1000.0, 1)
                o_unhedged = _opt_f(pos.get("unhedged_beta_usd"))
                if o_unhedged is None:
                    if bool(pos.get("beta_hedged", False)):
                        h_ntl = max(0.0, _f(pos.get("hedge_notional_usd")))
                        b_val = max(0.0, _f(pos.get("beta_value"), 1.0)) or 1.0
                        o_unhedged = round(abs(notional * b_val - h_ntl), 4)
                    else:
                        o_unhedged = round(notional, 2)
                open_event_timing = {
                    "target_event_ts": o_target,
                    "opened_lag_sec": o_lag,
                    "avg_unhedged_beta_usd": o_unhedged,
                }
            open_qual: str | None = None
            if strategy == "boros_paper":
                open_qual = _clean_str(pos.get("market_id"), key, default="") or None
            elif strategy == "micro_alpha_paper" and sleeve_tag:
                open_qual = sleeve_tag
            open_trade_id = make_trade_id(
                canon_sid,
                open_trade_id_pair(pos, pair),
                open_ms if open_ms > 0 else None,
                fallback_ts_ms=int(_f(st.get("last_tick_ms"))),
                qualifier=open_qual,
            )
            # Build entry_decision_audit + live_health for open position
            o_tot_locked = spot_l + marg_l
            o_cap_mult = _opt_f(pos.get("capital_lock_multiplier"))
            if o_cap_mult is None:
                o_cap_mult = round(o_tot_locked / notional, 3) if (o_tot_locked > 0.0 and notional > 0.0) else (0.25 if strategy == "boros_paper" else 1.0)
            o_spot_entry = (
                entry_spr
                if is_long_settle_open and entry_spr is not None
                else _first_opt_f(pos.get("spot_apr_at_entry"), pos.get("entry_funding_apr_pct"), entry_spr)
            )
            o_ewma24_entry = _first_opt_f(
                pos.get("ewma_24h_apr_at_entry"), pos.get("entry_ewma_apr_pct"), pos.get("ewma_floating_apr_pct")
            )
            o_ewma7d_entry = _opt_f(pos.get("ewma_7d_apr_at_entry"))
            o_sig_src = _clean_str(pos.get("signal_source"), default="")
            if not o_sig_src:
                if strategy == "boros_paper":
                    o_sig_src = "ewma_72h_floating" if pos.get("ewma_floating_apr_pct") is not None else "spot_1h_funding"
                elif strategy == "stat_arb_paper":
                    o_sig_src = "zscore_pairs"
                elif strategy == "micro_alpha_paper":
                    o_sig_src = "settlement_00" if sleeve_tag.startswith("settlement") else "h2_liq_wall"
                elif strategy == "xsec_alpha_paper":
                    o_sig_src = "xsec_24h_btc_resid_rev"
                elif strategy == "xs_funding_shock_paper":
                    o_sig_src = "xs_funding_shock_8h_168h"
                elif strategy == "xs_session_vol_paper":
                    o_sig_src = "xs_us_session_14d_vol_surge_12h"
                elif strategy == "xs_clv_pressure_paper":
                    o_sig_src = "xs_clv_14d_rank"
                elif strategy == "xs_funding_vr_paper":
                    o_sig_src = "xs_nfrc_30d_var_ratio_14d"
                elif strategy.startswith("xs_"):
                    o_sig_src = strategy
                elif strategy == "listing_short_paper":
                    o_sig_src = "listing_short_vol20m_btc15"
                elif strategy == "promoted_alpha_pool_paper":
                    o_sig_src = "promoted_neutral_alpha_pool_8feat"
                else:
                    o_sig_src = "ewma_funding_spread" if o_ewma24_entry is not None else "spot_1h_funding"
            o_locked_roe_entry = _first_opt_f(pos.get("locked_roe_at_entry_pct"), pos.get("gross_locked_roe_apr_pct"))
            if o_locked_roe_entry is None and entry_spr is not None and o_cap_mult > 0.0:
                o_locked_roe_entry = round(entry_spr / o_cap_mult, 2)
            o_bench_t0 = _opt_f(pos.get("benchmark_tier0_apr_at_entry"))
            if o_bench_t0 is None:
                o_bench_t0 = round(tier0_apr, 2)
            o_excess_entry = round(o_locked_roe_entry - o_bench_t0, 2) if o_locked_roe_entry is not None else None
            o_ttm_entry_h = _opt_f(pos.get("hours_to_maturity_at_entry"))
            if o_ttm_entry_h is None and strategy == "boros_paper":
                if _opt_f(pos.get("entry_days_to_maturity")) is not None:
                    o_ttm_entry_h = round(_f(pos.get("entry_days_to_maturity")) * 24.0, 2)
                elif _opt_f(pos.get("hours_to_maturity")) is not None:
                    o_ttm_entry_h = round(_f(pos.get("hours_to_maturity")) + _f(pos.get("hours_held")), 2)
            o_min_pb_h = _entry_payback_hours(pos.get("min_payback_hours_at_entry"), pos.get("entry_payback_hours"))
            if o_min_pb_h is None and notional > 0.0 and entry_spr is not None and entry_spr > 0.0:
                est_rt_c = max(abs(_f(pos.get("cum_cost_usd"))) * 2.0, abs(_f(pos.get("est_rt_cost_usd"))))
                o_min_pb_h = _compute_min_payback_hours(notional, est_rt_c, entry_spr)
            o_pb_exceeds = bool(
                o_ttm_entry_h is not None and o_ttm_entry_h > 0.0 and o_min_pb_h is not None and o_min_pb_h > o_ttm_entry_h
            )

            # Live health telemetry for open positions
            cur_spot_apr = _first_opt_f(pos.get("live_spot_spread_apr_pct"), pos.get("live_funding_apr_pct"))
            if cur_spot_apr is None and strategy == "boros_paper":
                b_sgn = 1.0 if str(pos.get("side") or "long_yu") == "long_yu" else -1.0
                if _opt_f(pos.get("last_floating_apr_pct")) is not None and _opt_f(pos.get("entry_fixed_apr_pct")) is not None:
                    cur_spot_apr = round(b_sgn * (_f(pos.get("last_floating_apr_pct")) - _f(pos.get("entry_fixed_apr_pct"))), 2)
            if cur_spot_apr is None:
                cur_spot_apr = avg_spr
            cur_ewma24_apr = _first_opt_f(pos.get("ewma_24h_apr_pct"), pos.get("ewma_spread_apr_pct"), avg_spr, cur_spot_apr)
            live_locked_roe = cap_eff["gross_roe_on_locked_pct"] if isinstance(cap_eff, dict) else None
            live_excess_t0 = cap_eff["excess_roe_vs_tier0_pct"] if isinstance(cap_eff, dict) else None

            o_funding_usd = _f(pos.get("cum_funding_usd"), _f(pos.get("funding_usd")))
            o_collat_yield_usd = _f(pos.get("cum_collateral_yield_usd")) if strategy == "spot_perp_paper" else 0.0
            if strategy == "listing_short_paper":
                ls_size = _f(pos.get("size"))
                ls_epx = _f(pos.get("entry_px"))
                ls_mpx = _f(pos.get("last_mark_px"), ls_epx) or ls_epx
                ls_bsize = _f(pos.get("btc_size"))
                ls_bepx = _f(pos.get("btc_entry_px"))
                ls_bmpx = _f(pos.get("last_btc_px"), ls_bepx) or ls_bepx
                o_basis_usd = ls_size * (ls_epx - ls_mpx) + ls_bsize * (ls_bmpx - ls_bepx)
            elif strategy == "stat_arb_paper" and pos.get("cum_pair_pnl_usd") is not None:
                o_basis_usd = _f(pos.get("cum_pair_pnl_usd")) - o_funding_usd
            elif strategy in xsec_ids and pos.get("cum_price_pnl_usd") is not None:
                o_basis_usd = _f(pos.get("cum_price_pnl_usd"))
            elif strategy == "boros_paper" and pos.get("mtm_value_usd") is not None:
                o_basis_usd = _f(pos.get("mtm_value_usd"))
            else:
                o_basis_usd = _f(pos.get("cum_basis_mtm_usd"))

            cum_cost_o = abs(_f(pos.get("cum_cost_usd"), _f(pos.get("costs_usd"))))
            # Fold realized partial-trim PnL/funding/basis/costs on still-open positions
            # (e.g. XSec / Stat-Arb PARTIAL_CLOSE rows) so open_rows + closed_rows reconcile to equity.
            if strategy == "micro_alpha_paper" and sleeve_tag:
                open_match_key = f"{pair}:{sleeve_tag}"
            elif strategy == "boros_paper":
                open_match_key = _clean_str(pos.get("market_id"), key, default=pair)
            else:
                open_match_key = pair
            open_partial_acc = partials_by_key.get(open_match_key) or (
                partials_by_key.get(str(key)) if str(key) != open_match_key else None
            )
            open_partial_net = 0.0
            folded_open_trims = False
            if isinstance(open_partial_acc, dict) and open_partial_acc.get("trims"):
                active_open_trims = [
                    tr_p
                    for tr_p in open_partial_acc["trims"]
                    if open_ms <= 0 or int(_f(tr_p.get("ts_ms"))) <= 0 or int(_f(tr_p.get("ts_ms"))) >= open_ms - 60_000
                ]
                if active_open_trims:
                    o_funding_usd += sum(_f(tr_p.get("funding_pnl")) for tr_p in active_open_trims)
                    o_basis_usd += sum(_f(tr_p.get("basis_pnl")) for tr_p in active_open_trims)
                    cum_cost_o += sum(abs(_f(tr_p.get("rt_cost"))) for tr_p in active_open_trims)
                    open_partial_net = sum(_f(tr_p.get("net_pnl")) for tr_p in active_open_trims)
                    folded_open_trims = True
            if not folded_open_trims:
                pos_p_cost = abs(
                    _f(pos.get("partial_realized_cost_usd"), _f(pos.get("partial_realized_fees_usd")))
                )
                pos_p_fund = _f(pos.get("partial_realized_funding_usd"))
                if pos.get("partial_realized_pnl_usd") is not None:
                    pos_p_net = _f(pos.get("partial_realized_pnl_usd"))
                    pos_p_gross = _f(
                        pos.get("partial_realized_gross_pnl_usd"),
                        pos_p_net + pos_p_cost,
                    )
                elif pos.get("partial_realized_gross_pnl_usd") is not None:
                    pos_p_gross = _f(pos.get("partial_realized_gross_pnl_usd"))
                    pos_p_net = pos_p_gross - pos_p_cost
                else:
                    pos_p_gross = 0.0
                    pos_p_net = 0.0
                if abs(pos_p_net) > 1e-9 or abs(pos_p_fund) > 1e-9 or pos_p_cost > 1e-9:
                    o_funding_usd += pos_p_fund
                    o_basis_usd += pos_p_gross - pos_p_fund
                    cum_cost_o += pos_p_cost
                    open_partial_net = pos_p_net
            est_rt_cost_o = _opt_f(pos.get("est_rt_cost_usd"))
            if est_rt_cost_o is None or est_rt_cost_o <= 0.0:
                est_rt_cost_o = cum_cost_o * 2.0 if cum_cost_o > 0.0 else 0.0
            earned_o = o_funding_usd + o_basis_usd + o_collat_yield_usd
            if strategy == "boros_paper" and pos.get("mtm_value_usd") is None:
                earned_o += _f(pos.get("mtm_value_usd"))
            o_net_pnl_usd = (
                round(o_funding_usd + o_basis_usd + o_collat_yield_usd - cum_cost_o, 4)
                if pos.get("net_pnl_usd") is None
                else round(_f(pos.get("net_pnl_usd")) + open_partial_net, 4)
            )
            o_gross_alpha_usd = round(o_funding_usd + o_basis_usd + o_collat_yield_usd, 4)
            if pos.get("net_pnl_usd") is not None:
                o_identity_diff = round((o_net_pnl_usd + cum_cost_o) - o_gross_alpha_usd, 4)
                if abs(o_identity_diff) > 1e-4:
                    o_basis_usd = round(o_basis_usd + o_identity_diff, 4)
                    o_gross_alpha_usd = round(o_funding_usd + o_basis_usd + o_collat_yield_usd, 4)
                    earned_o = o_funding_usd + o_basis_usd + o_collat_yield_usd
            o_payback_achieved = bool(pos.get("payback_achieved")) or (
                o_net_pnl_usd > 0.0 and (est_rt_cost_o <= 1e-6 or earned_o >= est_rt_cost_o - 1e-6)
            )
            if o_payback_achieved:
                pb_prog_pct = 100.0
            elif est_rt_cost_o > 1e-6:
                pb_prog_pct = round(max(0.0, min(100.0, (earned_o / est_rt_cost_o) * 100.0)), 1)
            else:
                pb_prog_pct = 0.0
            rem_be_usd = max(0.0, est_rt_cost_o - earned_o)
            eff_live_apr = cur_ewma24_apr if cur_ewma24_apr is not None else cur_spot_apr
            if rem_be_usd <= 1e-6:
                eta_be_h: float | None = 0.0
            elif notional > 0.0 and eff_live_apr is not None and eff_live_apr > 0.0:
                hr_earn = notional * (eff_live_apr / 100.0) / 8760.0
                eta_be_h = round(rem_be_usd / hr_earn, 1) if hr_earn > 1e-6 else None
            else:
                eta_be_h = None

            exit_rules: list[tuple[float, str]] = []
            if has_funding_apr:
                if live_excess_t0 is not None:
                    exit_rules.append((live_excess_t0, "reserve_opportunity_cost"))
                if eff_live_apr is not None:
                    exit_floor = -25.0 if strategy == "boros_paper" else 0.0
                    exit_rules.append((eff_live_apr - exit_floor, "spread_inversion"))
            if exit_rules:
                nearest_dist, nearest_rule = min(exit_rules, key=lambda x: x[0])
                dist_exit_apr: float | None = round(nearest_dist, 2)
                nearest_rule_out: str | None = nearest_rule
            else:
                dist_exit_apr = None
                nearest_rule_out = None
            o_dir = _clean_str(pos.get("direction"), pos.get("side"), default="") or None
            if o_dir is None:
                o_short_hl = pos["short_hl"] if isinstance(pos.get("short_hl"), bool) else None
                if o_short_hl is not None:
                    o_dir = "short_hl" if o_short_hl else "long_hl"
                elif strategy == "stat_arb_paper":
                    _o_sgn = _opt_f(pos.get("sign_a"))
                    if _o_sgn is not None and abs(_o_sgn) > 0.0:
                        o_dir = "long_a_short_b" if _o_sgn > 0.0 else "short_a_long_b"
                elif strategy == "hip3_paper":
                    _o_ss = _clean_str(pos.get("short_symbol"), default="")
                    _o_ls = _clean_str(pos.get("long_symbol"), default="")
                    if _o_ss and _o_ls:
                        o_dir = f"short_{_o_ss}/long_{_o_ls}"
                elif strategy == "listing_short_paper":
                    o_dir = "short_listing/long_btc"
            o_symbol = (
                _clean_str(pos.get("symbol"), pos.get("coin"), pos.get("base_symbol"), pos.get("pair_id"), pair, default="")
                or pair
            )
            _o_sd = _clean_str(pos.get("short_dex"), default="")
            _o_ld = _clean_str(pos.get("long_dex"), default="")
            o_venue = (
                _clean_str(
                    pos.get("venue"),
                    pos.get("cex_venue"),
                    pos.get("other_dex"),
                    f"{_o_sd}/{_o_ld}" if (_o_sd and _o_ld) else "",
                    default="",
                )
                or ("boros" if strategy == "boros_paper" else "hyperliquid")
            )
            o_hold_hours = _opt_f(pos.get("hours_held"))
            if o_hold_hours is None:
                st_last_ms = int(_f(st.get("last_tick_ms")))
                o_hold_hours = round((st_last_ms - open_ms) / 3_600_000.0, 2) if (open_ms > 0 and st_last_ms > open_ms) else 0.0
            open_row: dict[str, Any] = {
                "trade_id": open_trade_id,
                "strategy": strategy,
                "strategy_id": canon_sid,
                "mode": s_mode,
                "build_sha": _clean_str(pos.get("build_sha"), st_sha, default="") or None,
                "config_hash": _clean_str(pos.get("config_hash"), st_cfg_hash, default="") or None,
                "status": "open",
                "pair": pair,
                "symbol": o_symbol,
                "venue": o_venue,
                "legs": legs,
                **({"direction": o_dir} if o_dir is not None else {}),
                "opened_at": _fmt_utc_or_norm(open_ms, pos.get("opened_at_utc")),
                "opened_at_ms": open_ms if open_ms > 0 else None,
                "closed_at": None,
                "closed_at_ms": None,
                "hold_hours": round(o_hold_hours, 2),
                "notional_usd": round(notional, 2),
                "entry_spread_apr": entry_spr,
                "avg_realized_spread_apr": avg_spr,
                "exit_spread_apr": None,
                "entry_cost_bps": None,
                "exit_cost_bps": None,
                "round_trip_cost_usd": round(cum_cost_o, 4),
                "gross_alpha_usd": o_gross_alpha_usd,
                "funding_pnl_usd": round(o_funding_usd, 4),
                "basis_pnl_usd": round(o_basis_usd, 4),
                "basis_or_pair_pnl_usd": round(o_basis_usd, 4),
                **({"collateral_yield_usd": round(o_collat_yield_usd, 4)} if abs(o_collat_yield_usd) > 1e-6 else {}),
                "settlement_capture_usd": 0.0,
                "net_pnl_usd": o_net_pnl_usd,
                # The part of net_pnl_usd already booked by partial closes; the rest is the open mark-to-market.
                **({"partial_realized_pnl_usd": round(open_partial_net, 4)} if abs(open_partial_net) > 1e-6 else {}),
                "payback_achieved": o_payback_achieved,
                "exit_reason": None,
                "exit_reason_raw": None,
                "capital_efficiency": cap_eff,
                "entry_decision_audit": {
                    "signal_source": o_sig_src,
                    "spot_apr_at_entry": round(o_spot_entry, 2) if o_spot_entry is not None else None,
                    "ewma_24h_apr_at_entry": round(o_ewma24_entry, 2) if o_ewma24_entry is not None else None,
                    "ewma_7d_apr_at_entry": round(o_ewma7d_entry, 2) if o_ewma7d_entry is not None else None,
                    "capital_lock_multiplier": round(o_cap_mult, 3),
                    "locked_roe_at_entry_pct": round(o_locked_roe_entry, 2) if o_locked_roe_entry is not None else None,
                    "benchmark_tier0_apr_at_entry": round(o_bench_t0, 2),
                    "excess_roe_at_entry_pct": o_excess_entry,
                    "hours_to_maturity_at_entry": round(o_ttm_entry_h, 2) if o_ttm_entry_h is not None else None,
                    "payback_exceeds_maturity": o_pb_exceeds,
                },
                "live_health": {
                    "current_spread_spot_apr": round(cur_spot_apr, 2) if cur_spot_apr is not None else None,
                    "current_spread_ewma_24h_apr": round(cur_ewma24_apr, 2) if cur_ewma24_apr is not None else None,
                    "live_locked_roe_pct": live_locked_roe,
                    "live_excess_vs_tier0_pct": live_excess_t0,
                    "payback_progress_pct": pb_prog_pct,
                    "eta_to_breakeven_hours": eta_be_h,
                    "distance_to_exit_trigger_apr": dist_exit_apr,
                    "nearest_exit_rule": nearest_rule_out,
                },
                "max_adverse_excursion_bps": _first_opt_f(pos.get("mae_bps"), pos.get("max_adverse_excursion_bps")),
                "max_favorable_excursion_bps": _first_opt_f(pos.get("mfe_bps"), pos.get("max_favorable_excursion_bps")),
            }
            if open_event_timing is not None:
                open_row["event_timing"] = open_event_timing
            open_rows.append(open_row)
    return open_rows
