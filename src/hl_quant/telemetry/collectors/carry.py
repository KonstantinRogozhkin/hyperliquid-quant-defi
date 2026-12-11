"""Carry sleeve collectors: HIP-3, Cross-DEX/CEXxDEX/Stat-Arb paper ledgers, scanners and Spot+Perp."""

from __future__ import annotations

from hl_quant.telemetry.core import MetricsContext, _num, _PromBuilder


def collect_hip3(b: _PromBuilder, ctx: MetricsContext) -> None:
    """4. HIP-3 split-margin paper ledger, HIP-3 market snapshot, HLP APR and frontier persistence."""
    overview = ctx.overview
    hp = overview.get("hip3_paper")
    if isinstance(hp, dict):
        b.emit("hl_hip3_paper_equity_usd", hp.get("equity_usd"), help_text="HIP-3 split-margin paper equity USD")
        b.emit("hl_hip3_paper_return_pct", hp.get("return_pct"), help_text="HIP-3 paper cumulative return percentage")
        b.emit("hl_hip3_paper_margin_locked_usd", hp.get("margin_locked_usd"), help_text="HIP-3 independent split-margin locked USD")
        b.emit(
            "hl_hip3_paper_margin_utilization_pct",
            hp.get("margin_utilization_pct"),
            help_text="HIP-3 split-margin utilization percentage",
        )
        b.emit("hl_hip3_paper_funding_usd", hp.get("cum_funding_usd"), help_text="HIP-3 cumulative paper funding PnL USD")
        b.emit("hl_hip3_paper_basis_mtm_usd", hp.get("cum_basis_mtm_usd"), help_text="HIP-3 cumulative paper basis MTM USD")
        b.emit("hl_hip3_paper_costs_usd", hp.get("cum_costs_usd"), help_text="HIP-3 cumulative paper fees & slippage USD")
        positions = hp.get("positions") or {}
        if isinstance(positions, dict):
            b.emit("hl_hip3_paper_open_pairs", len(positions), help_text="Active HIP-3 paper pairs")
            hp_pair_aprs = [
                _num(p.get("live_spread_apr_pct"))
                for p in positions.values()
                if isinstance(p, dict) and _num(p.get("live_spread_apr_pct")) is not None
            ]
            b.emit(
                "hl_hip3_paper_avg_pair_apr_pct",
                round(sum(x for x in hp_pair_aprs if x is not None) / len(hp_pair_aprs), 2) if hp_pair_aprs else 0.0,
                help_text="Unweighted average live spread APR % across open HIP-3 pairs",
            )
            for sym, pos in positions.items():
                if not isinstance(pos, dict):
                    continue
                plbl = {
                    "symbol": sym,
                    "short_dex": pos.get("short_dex", ""),
                    "long_dex": pos.get("long_dex", ""),
                    "margin_mode": pos.get("margin_mode", "cross"),
                }
                b.emit("hl_hip3_paper_pair_live_apr_pct", pos.get("live_spread_apr_pct"), help_text="Live HIP-3 pair spread APR %", labels=plbl)
                b.emit("hl_hip3_paper_pair_oracle_div_bps", pos.get("live_oracle_div_bps"), help_text="Live HIP-3 pair oracle divergence bps", labels=plbl)
                b.emit("hl_hip3_paper_pair_net_pnl_usd", pos.get("net_pnl_usd"), help_text="Live HIP-3 pair net PnL USD", labels=plbl)
                b.emit("hl_hip3_paper_pair_notional_usd", pos.get("leg_notional_usd"), help_text="Live HIP-3 pair per-leg notional USD", labels=plbl)
        b.emit(
            "hl_hip3_paper_closed_pairs_total",
            hp.get("closed_pairs_count"),
            metric_type="counter",
            help_text="Closed HIP-3 paper pairs",
        )
        b.emit(
            "hl_hip3_paper_payback_achieved_total",
            hp.get("payback_achieved_count"),
            metric_type="counter",
            help_text="Closed HIP-3 pairs that achieved entry fee payback",
        )

    hip3_snap = overview.get("hip3")
    if isinstance(hip3_snap, dict):
        b.emit("hl_hip3_day_volume_usd", hip3_snap.get("total_hip3_day_vol_usd"), help_text="Total 24h volume across HIP-3 builders USD")
        b.emit("hl_hip3_active_markets", hip3_snap.get("active_markets_count"), help_text="Active HIP-3 builder markets")

    fh = overview.get("frontier_history")
    hlp_apr_val: float | None = None
    if isinstance(fh, dict):
        hlp_apr_val = _num(fh.get("hlp_apr_pct"))
        b.emit("hl_hlp_apr_pct", hlp_apr_val, help_text="HLP Vault benchmark APR %")
        best_ys = fh.get("best_yield_strategy")
        if isinstance(best_ys, dict):
            b.emit("hl_yield_stack_best_net_apr_pct", best_ys.get("net_apr_pct"), help_text="Best composable HyperEVM yield stack net APR %")
        for row in (fh.get("hip3_persistence") or [])[:10]:
            if not isinstance(row, dict) or not row.get("base_symbol"):
                continue
            rlbl = {"symbol": row["base_symbol"]}
            b.emit("hl_hip3_persistence_clean_streak", row.get("clean_streak"), help_text="Consecutive clean HIP-3 ticks", labels=rlbl)
            b.emit("hl_hip3_persistence_latest_apr_pct", row.get("latest_apr_pct"), help_text="Latest HIP-3 cross-builder APR %", labels=rlbl)
            b.emit(
                "hl_hip3_persistence_oracle_div_bps",
                row.get("median_oracle_div_bps"),
                help_text="Median HIP-3 builder oracle divergence bps",
                labels=rlbl,
            )
    ctx.hp = hp
    ctx.hlp_apr_val = hlp_apr_val


def collect_cross_dex_and_scans(b: _PromBuilder, ctx: MetricsContext) -> None:
    """5. Cross-DEX paper v2, CEXxDEX, Stat-Arb, HLP hedge, reconciliation and the 5-DEX scanner."""
    overview = ctx.overview
    cdp = overview.get("cross_dex_paper")
    if isinstance(cdp, dict):
        b.emit("hl_cross_dex_paper_equity_usd", cdp.get("equity_usd"), help_text="Cross-DEX Paper v2 equity USD")
        b.emit("hl_cross_dex_paper_funding_usd", cdp.get("cum_funding_usd"), help_text="Cross-DEX cumulative funding PnL USD")
        b.emit("hl_cross_dex_paper_basis_mtm_usd", cdp.get("cum_basis_mtm_usd"), help_text="Cross-DEX cumulative basis MTM USD")
        b.emit("hl_cross_dex_paper_costs_usd", cdp.get("cum_costs_usd"), help_text="Cross-DEX cumulative fees & slippage USD")
        cpos = cdp.get("positions") or {}
        if isinstance(cpos, dict):
            b.emit("hl_cross_dex_paper_open_pairs", len(cpos), help_text="Active Cross-DEX paper pairs")
            cd_pair_aprs = [
                _num(p.get("live_spread_apr_pct"))
                for p in cpos.values()
                if isinstance(p, dict) and _num(p.get("live_spread_apr_pct")) is not None
            ]
            b.emit(
                "hl_cross_dex_paper_avg_pair_apr_pct",
                round(sum(x for x in cd_pair_aprs if x is not None) / len(cd_pair_aprs), 2) if cd_pair_aprs else 0.0,
                help_text="Unweighted average live spread APR % across open Cross-DEX pairs",
            )
            for coin, pos in cpos.items():
                if not isinstance(pos, dict):
                    continue
                clbl = {"coin": coin, "other_dex": pos.get("other_dex", "lighter")}
                b.emit("hl_cross_dex_paper_pair_live_apr_pct", pos.get("live_spread_apr_pct"), help_text="Live Cross-DEX pair spread APR %", labels=clbl)
                b.emit("hl_cross_dex_paper_pair_net_pnl_usd", pos.get("net_pnl_usd"), help_text="Live Cross-DEX pair net PnL USD", labels=clbl)
                b.emit("hl_cross_dex_paper_pair_notional_usd", pos.get("leg_notional_usd"), help_text="Live Cross-DEX pair leg notional USD", labels=clbl)
        b.emit(
            "hl_cross_dex_paper_closed_pairs_total",
            cdp.get("closed_pairs_count"),
            metric_type="counter",
            help_text="Closed Cross-DEX paper pairs",
        )

    cxdp = overview.get("cex_dex_paper")
    if isinstance(cxdp, dict):
        b.emit("hl_cex_dex_paper_equity_usd", cxdp.get("equity_usd"), help_text="CEXxDEX Multi-Venue Paper equity USD")
        b.emit("hl_cex_dex_paper_funding_usd", cxdp.get("cum_funding_usd"), help_text="CEXxDEX cumulative funding PnL USD")
        b.emit("hl_cex_dex_paper_costs_usd", cxdp.get("cum_costs_usd"), help_text="CEXxDEX cumulative fees & slippage USD")
        cxpos = cxdp.get("positions") or {}
        if isinstance(cxpos, dict):
            b.emit("hl_cex_dex_paper_open_pairs", len(cxpos), help_text="Active CEXxDEX paper pairs")

    sap = overview.get("stat_arb_paper")
    if isinstance(sap, dict):
        b.emit("hl_stat_arb_paper_equity_usd", sap.get("equity_usd"), help_text="Zero-Beta Stat-Arb Paper equity USD")
        b.emit("hl_stat_arb_paper_pnl_usd", sap.get("cum_pair_pnl_usd"), help_text="Stat-Arb cumulative pair PnL USD")
        sapos = sap.get("positions") or {}
        if isinstance(sapos, dict):
            b.emit("hl_stat_arb_paper_open_pairs", len(sapos), help_text="Active Stat-Arb paper pairs")

    hh = overview.get("hlp_hedge")
    if isinstance(hh, dict):
        b.emit("hl_hlp_net_directional_pct", hh.get("hlp_net_directional_pct"), help_text="HLP vault net directional exposure %")

    rec = overview.get("reconciliation")
    rec_ok = 1.0 if (not isinstance(rec, dict) or rec.get("ok") is not False) else 0.0
    rec_drift = _num(rec.get("total_pos_drift_usd")) if isinstance(rec, dict) else 0.0
    b.emit("hl_reconciliation_ok", rec_ok, help_text="1 if local ledger matches exchange clearinghouse within tolerance else 0")
    b.emit("hl_reconciliation_drift_usd", rec_drift if rec_drift is not None else 0.0, help_text="Total absolute position drift USD vs exchange")

    cd_all = overview.get("cross_dex_all")
    if isinstance(cd_all, list) and cd_all:
        aprs = [_num(r.get("spread_apr_pct")) for r in cd_all if isinstance(r, dict)]
        valid_aprs = [x for x in aprs if x is not None]
        b.emit("hl_cross_dex_scan_opportunities_count", len(cd_all), help_text="Top 5-DEX scan opportunities count")
        if valid_aprs:
            b.emit("hl_cross_dex_scan_top_apr_pct", max(valid_aprs), help_text="Top 5-DEX live funding spread APR %")
    ctx.cdp = cdp


def collect_spot_perp(b: _PromBuilder, ctx: MetricsContext) -> None:
    """9a. HyperCore Spot+Perp (+10% HLP) paper ledger, risk telemetry and eligible-pair scanner."""
    overview = ctx.overview
    sp = overview.get("spot_perp_paper")
    sp_nav_guards = 0
    if isinstance(sp, dict):
        sp_nav_guards = int(sp.get("nav_guard_triggers", 0) or 0)
        b.emit("hl_spot_perp_equity_usd", sp.get("equity_usd"), help_text="HyperCore Spot+Perp paper equity USD")
        b.emit("hl_spot_perp_return_pct", sp.get("return_pct"), help_text="HyperCore Spot+Perp paper return %")
        b.emit("hl_spot_perp_blended_apr_pct", sp.get("blended_portfolio_apr_pct"), help_text="Spot+Perp + 10% HLP blended portfolio APR %")
        b.emit("hl_spot_perp_hlp_reserve_usd", sp.get("hlp_reserve_usd"), help_text="Spot+Perp HLP reserve allocation USD")
        b.emit("hl_spot_perp_hlp_reserve_share_pct", sp.get("hlp_reserve_share_pct"), help_text="Spot+Perp HLP reserve share %")
        b.emit("hl_spot_perp_free_cash_usd", sp.get("free_cash_usd"), help_text="Spot+Perp free USDC cash buffer USD")
        b.emit("hl_spot_perp_funding_usd", sp.get("cum_funding_usd"), help_text="Spot+Perp cumulative funding PnL USD")
        b.emit("hl_spot_perp_hlp_yield_usd", sp.get("cum_hlp_yield_usd"), help_text="Spot+Perp cumulative HLP reserve yield USD")
        b.emit("hl_spot_perp_basis_mtm_usd", sp.get("cum_basis_mtm_usd"), help_text="Spot+Perp cumulative basis MTM USD")
        b.emit("hl_spot_perp_costs_usd", sp.get("cum_costs_usd"), help_text="Spot+Perp cumulative fees & slippage USD")
        b.emit(
            "hl_spot_perp_nav_guard_triggers_total",
            sp_nav_guards,
            metric_type="counter",
            help_text="Spot+Perp bounded NAV sanity guard triggers",
        )
        sp_pos = sp.get("positions") or {}
        if isinstance(sp_pos, dict):
            b.emit("hl_spot_perp_open_positions", len(sp_pos), help_text="Open HyperCore Spot+Perp pairs")
            for sym, pos in sp_pos.items():
                if not isinstance(pos, dict):
                    continue
                raw_sp_pair = str(pos.get("spot_pair") or "").strip()
                sp_tok = str(pos.get("spot_token") or "").strip()
                sp_pair_lbl = f"{sp_tok or sym}/USDC ({raw_sp_pair})" if raw_sp_pair.startswith("@") else (raw_sp_pair or f"{sp_tok or sym}/USDC")
                slbl = {
                    "symbol": sym,
                    "spot_pair": sp_pair_lbl,
                    "tier": str(pos.get("asset_tier") or ""),
                }
                b.emit("hl_spot_perp_position_notional_usd", pos.get("perp_notional_usd"), help_text="Open Spot+Perp hedged notional USD", labels=slbl)
                b.emit("hl_spot_perp_position_live_apr_pct", pos.get("live_funding_apr_pct"), help_text="Open Spot+Perp live funding APR %", labels=slbl)
                b.emit("hl_spot_perp_position_net_pnl_usd", pos.get("net_pnl_usd"), help_text="Open Spot+Perp net PnL USD", labels=slbl)
                b.emit("hl_spot_perp_position_perp_lev", pos.get("effective_perp_leverage"), help_text="Open Spot+Perp effective perp leverage", labels=slbl)
        sp_rt = sp.get("risk_telemetry")
        if isinstance(sp_rt, dict):
            b.emit("hl_spot_perp_gross_leverage", sp_rt.get("gross_leverage"), help_text="Spot+Perp current gross leverage")
            b.emit("hl_spot_perp_leverage_30d_max", sp_rt.get("leverage_30d_max"), help_text="Spot+Perp 30D max gross leverage")
            b.emit("hl_spot_perp_net_delta_pct", sp_rt.get("net_delta_pct"), help_text="Spot+Perp net delta % of equity")
            b.emit("hl_spot_perp_min_perp_liq_distance_pct", sp_rt.get("min_perp_liq_distance_pct"), help_text="Spot+Perp minimum short-perp liquidation distance %")

    sp_scan = overview.get("spot_perp_scan")
    if isinstance(sp_scan, dict):
        opps = [o for o in (sp_scan.get("opportunities") or []) if isinstance(o, dict)]
        elig = [o for o in opps if bool(o.get("eligible"))]
        b.emit("hl_spot_perp_scan_eligible_pairs", len(elig), help_text="L2-eligible HyperCore Spot+Perp carry pairs")
        if elig:
            top_apr = max(_num(o.get("funding_apr_pct")) or 0.0 for o in elig)
            b.emit("hl_spot_perp_scan_top_apr_pct", top_apr, help_text="Top L2-eligible HyperCore Spot+Perp funding APR %")
    ctx.sp = sp
    ctx.sp_nav_guards = sp_nav_guards
