"""Live Testnet ALO execution: attribution, audit/kill-switch state, 15m risk probe and the strategy row."""

from __future__ import annotations

from hl_quant.telemetry.collectors.leaderboard import leaderboard_lookups
from hl_quant.telemetry.collectors.strategies import _emit_strategy_row
from hl_quant.telemetry.core import MetricsContext, _num, _obs_ms, _PromBuilder


def collect_testnet_attribution(b: _PromBuilder, ctx: MetricsContext) -> None:
    """3. Testnet ALO execution & post-trade attribution (+ per-coin risk) and latest audit cycle state."""
    overview = ctx.overview
    attr = overview.get("attribution")
    testnet_last_ok = True
    if isinstance(attr, dict):
        b.emit("hl_testnet_equity_usd", attr.get("equity_usd"), help_text="Live Testnet Unified Account equity USD")
        b.emit("hl_testnet_perps_equity_usd", attr.get("perps_equity_usd"), help_text="Testnet Perps sub-account value USD")
        b.emit("hl_testnet_net_pnl_usd", attr.get("net_attributed_pnl_usd"), help_text="Net attributed Testnet PnL USD")
        b.emit("hl_testnet_realized_pnl_usd", attr.get("realized_price_pnl_usd"), help_text="Realized price PnL USD")
        b.emit("hl_testnet_unrealized_pnl_usd", attr.get("unrealized_price_pnl_usd"), help_text="Unrealized price PnL USD")
        b.emit("hl_testnet_funding_pnl_usd", attr.get("funding_pnl_usd"), help_text="Cumulative Testnet funding PnL USD")
        b.emit("hl_testnet_fees_usd", attr.get("fees_usd"), help_text="Cumulative Testnet fees USD")
        b.emit("hl_testnet_open_positions", attr.get("open_positions_count"), help_text="Open Testnet perp positions")
        # Hyperliquid `userFills` is a rolling <=2,000-fill window, so count/volume can decrease as old fills age out -> gauge.
        b.emit("hl_testnet_total_fills", attr.get("total_fills"), help_text="Tracked Testnet fills in active userFills window")
        b.emit("hl_testnet_volume_usd", attr.get("total_volume_usd"), help_text="Tracked Testnet fill volume USD in active userFills window")
        b.emit("hl_testnet_perps_withdrawable_usd", attr.get("withdrawable_usd"), help_text="Testnet account withdrawable USDC")
        b.emit("hl_testnet_maker_share_pct", attr.get("maker_volume_share_pct"), help_text="Maker volume share percentage")
        b.emit("hl_testnet_alo_fill_rate_pct", attr.get("real_alo_fill_rate_pct"), help_text="Real ALO post-only fill rate percentage")
        b.emit("hl_testnet_effective_fee_bps", attr.get("effective_fee_bps"), help_text="Effective fee in bps")
        b.emit("hl_testnet_vw_markout_bps", attr.get("vw_markout_bps"), help_text="Volume-weighted markout in bps")
        b.emit("hl_testnet_min_liq_distance_pct", attr.get("min_liq_distance_pct"), help_text="Minimum liquidation distance percentage")
        b.emit("hl_testnet_api_reqs_per_usd_vol", attr.get("api_reqs_per_usd_vol"), help_text="API requests per USD volume")
        b.emit("hl_testnet_liq_warnings", len(attr.get("liq_warnings") or []), help_text="Active liquidation warnings")
        b.emit("hl_testnet_adl_warnings", len(attr.get("adl_warnings") or []), help_text="Active ADL rank warnings")

        for crow in attr.get("per_coin") or []:
            if not isinstance(crow, dict) or not crow.get("coin"):
                continue
            if abs(_num(crow.get("position_sz")) or 0.0) <= 1e-12 and (_num(crow.get("position_usd")) or 0.0) <= 0.0:
                continue
            clbl = {"coin": str(crow["coin"]), "leverage_mode": str(crow.get("leverage_mode") or "cross")}
            b.emit("hl_testnet_position_usd", crow.get("position_usd"), help_text="Testnet open position notional USD", labels=clbl)
            b.emit("hl_testnet_position_net_pnl_usd", crow.get("net_pnl_usd"), help_text="Testnet per-coin net PnL USD", labels=clbl)
            b.emit("hl_testnet_position_liq_distance_pct", crow.get("liq_distance_pct"), help_text="Testnet per-coin liquidation distance %", labels=clbl)
            b.emit("hl_testnet_position_adl_rank", crow.get("adl_rank_score"), help_text="Testnet per-coin ADL rank score", labels=clbl)
            b.emit("hl_testnet_position_maker_share_pct", crow.get("maker_share_pct"), help_text="Testnet per-coin maker fill share %", labels=clbl)

    testnet_hwm_val: float | None = None
    audit_recent = overview.get("testnet_audit_recent")
    if isinstance(audit_recent, list) and audit_recent:
        dict_audits = [rec for rec in audit_recent if isinstance(rec, dict)]
        latest_audit = (
            next((rec for rec in dict_audits if str(rec.get("mode") or "") != "dry_run"), dict_audits[0])
            if dict_audits
            else None
        )
        if isinstance(latest_audit, dict):
            raw_status = str(latest_audit.get("status") or "")
            testnet_last_ok = raw_status == "ok"
            testnet_hwm_val = _num(latest_audit.get("high_water_mark_usd"))
            if not testnet_last_ok and raw_status == "kill_switch_triggered":
                viols = [str(v) for v in (latest_audit.get("violations") or [])]
                only_missing_quote = bool(viols) and all(v.startswith("missing_quote:") for v in viols)
                derisk_mode = str(latest_audit.get("derisk_mode") or "")
                risk_snap = overview.get("testnet_risk")
                audit_ms = _num(latest_audit.get("ts_ms")) or 0.0
                probe_ms = _obs_ms(risk_snap) if isinstance(risk_snap, dict) else None
                if (
                    only_missing_quote
                    and derisk_mode == "orphan_unwind_only"
                    and isinstance(risk_snap, dict)
                    and probe_ms is not None
                    and probe_ms > audit_ms
                    and int(_num(risk_snap.get("unknown_books")) or 0) == 0
                    and int(_num(risk_snap.get("unmanaged_orphan_positions")) or 0) == 0
                    and (_num(risk_snap.get("drawdown_pct")) or 0.0)
                    < (
                        _num(risk_snap.get("kill_switch_drawdown_pct"))
                        if _num(risk_snap.get("kill_switch_drawdown_pct")) is not None
                        else 5.0
                    )
                ):
                    testnet_last_ok = True
                elif (
                    derisk_mode == "flatten"
                    # A capital-floor flatten stays latched across HWM re-anchors (operator re-arm).
                    and not any(v.startswith("capital_floor") for v in viols)
                    and isinstance(risk_snap, dict)
                    and probe_ms is not None
                    and probe_ms > audit_ms
                    and _num(risk_snap.get("gross_leverage")) is not None
                    and (_num(risk_snap.get("gross_leverage")) or 0.0) <= 0.01
                    and int(_num(risk_snap.get("unmanaged_orphan_positions")) or 0) == 0
                    and (_num(risk_snap.get("drawdown_pct")) or 0.0)
                    < (
                        _num(risk_snap.get("kill_switch_drawdown_pct"))
                        if _num(risk_snap.get("kill_switch_drawdown_pct")) is not None
                        else 5.0
                    )
                    and (
                        (_num(risk_snap.get("hwm_reanchored_at_ms")) or 0.0) > audit_ms
                        or (
                            _num(risk_snap.get("high_water_mark_usd")) is not None
                            and testnet_hwm_val is not None
                            and (_num(risk_snap.get("high_water_mark_usd")) or 0.0) < testnet_hwm_val - 1e-6
                        )
                    )
                ):
                    testnet_last_ok = True
                    testnet_hwm_val = _num(risk_snap.get("high_water_mark_usd")) or testnet_hwm_val
            b.emit("hl_testnet_hwm_usd", testnet_hwm_val, help_text="Testnet equity high-water mark USD")
            b.emit(
                "hl_testnet_last_cycle_ok",
                testnet_last_ok,
                help_text="1 if latest Testnet rebalance cycle succeeded",
            )
            b.emit("hl_testnet_last_cycle_placed", latest_audit.get("placed_count"), help_text="ALO orders placed in latest cycle")
            b.emit(
                "hl_testnet_last_cycle_skipped_unquoted",
                len(latest_audit.get("skipped_unquoted_coins") or []),
                help_text="Unquoted Testnet coins skipped in latest cycle",
            )
            orphans = latest_audit.get("orphan_positions")
            if isinstance(orphans, dict):
                b.emit(
                    "hl_testnet_orphan_positions",
                    len(orphans),
                    help_text="Open Testnet positions currently unquoted and unmanaged",
                )
    ctx.attr = attr
    ctx.testnet_last_ok = testnet_last_ok
    ctx.testnet_hwm_val = testnet_hwm_val


def collect_testnet_risk(b: _PromBuilder, ctx: MetricsContext) -> None:
    """3b. Read-only 15m live Testnet risk probe (equity vs HWM, orphans, mark-vs-oracle)."""
    overview = ctx.overview
    risk = overview.get("testnet_risk")
    if isinstance(risk, dict):
        b.emit("hl_testnet_live_equity_usd", risk.get("equity_usd"), help_text="Live Testnet equity USD from 15m risk probe")
        b.emit("hl_testnet_live_free_margin_usd", risk.get("free_margin_usd"), help_text="Live Testnet free margin USD from 15m risk probe")
        b.emit("hl_testnet_drawdown_pct", risk.get("drawdown_pct"), help_text="Live Testnet drawdown below equity HWM, percent")
        b.emit(
            "hl_testnet_drawdown_headroom_pct",
            risk.get("drawdown_headroom_pct"),
            help_text="Percentage points left before the executor drawdown kill-switch",
        )
        b.emit("hl_testnet_gross_leverage", risk.get("gross_leverage"), help_text="Live Testnet gross notional / equity")
        b.emit("hl_testnet_live_open_positions", risk.get("open_positions"), help_text="Live Testnet open perp positions")
        b.emit(
            "hl_testnet_unrealized_pnl_mark_usd",
            risk.get("unrealized_pnl_mark_usd"),
            help_text="Live Testnet unrealized PnL at exchange mark price USD",
        )
        b.emit(
            "hl_testnet_unrealized_pnl_oracle_usd",
            risk.get("unrealized_pnl_oracle_usd"),
            help_text="Live Testnet unrealized PnL re-priced at oracle USD",
        )
        b.emit(
            "hl_testnet_mark_oracle_pnl_gap_pct",
            risk.get("mark_oracle_pnl_gap_pct"),
            help_text="Abs(mark uPnL - oracle uPnL) as percent of Testnet equity",
        )
        b.emit(
            "hl_testnet_mark_oracle_max_dev_pct",
            risk.get("max_mark_oracle_dev_pct"),
            help_text="Largest signed mark/oracle - 1 deviation across open Testnet positions, percent",
        )
        r_orphans = risk.get("orphan_positions")
        if isinstance(r_orphans, dict):
            b.emit(
                "hl_testnet_live_orphan_positions",
                len(r_orphans),
                help_text="Live Testnet positions without a two-sided book (unmanageable by ALO planner)",
            )
            unmanaged = _num(risk.get("unmanaged_orphan_positions"))
            b.emit(
                "hl_testnet_unmanaged_orphan_positions",
                int(unmanaged) if unmanaged is not None else len(r_orphans),
                help_text="Non-dust live Testnet orphan positions not retained in target weights and without a resting unwind order",
            )
        b.emit("hl_testnet_live_orphan_notional_usd", risk.get("orphan_notional_usd"), help_text="Gross USD notional of live Testnet orphan positions")
        b.emit(
            "hl_testnet_live_orphan_unrealized_pnl_usd",
            risk.get("orphan_unrealized_pnl_usd"),
            help_text="Mark-based unrealized PnL of live Testnet orphan positions USD",
        )
        b.emit(
            "hl_testnet_peak_equity_usd",
            risk.get("peak_equity_usd"),
            help_text="All-time flow-adjusted Testnet peak equity USD (never re-anchored)",
        )
        b.emit(
            "hl_testnet_drawdown_from_peak_pct",
            risk.get("drawdown_from_peak_pct"),
            help_text="Live Testnet drawdown below the all-time peak equity, percent",
        )
        b.emit(
            "hl_testnet_max_drawdown_pct",
            risk.get("max_drawdown_pct"),
            help_text="All-time maximum Testnet drawdown below peak equity, percent (survives HWM re-anchors)",
        )
        b.emit(
            "hl_testnet_capital_loss_pct",
            risk.get("capital_loss_pct"),
            help_text="Live Testnet loss versus net deposited capital, percent",
        )
        b.emit(
            "hl_testnet_capital_floor_headroom_pct",
            risk.get("capital_floor_headroom_pct"),
            help_text="Percentage points left before the executor capital-floor kill-switch",
        )
        obs_ms = _num(risk.get("observed_at_ms"))
        if obs_ms is not None and obs_ms > 0:
            b.emit("hl_testnet_risk_observed_ts_seconds", obs_ms / 1000.0, help_text="Unix time of the latest Testnet risk probe")
        for crow in risk.get("per_coin") or []:
            if not isinstance(crow, dict) or not crow.get("coin"):
                continue
            rl = {"coin": str(crow["coin"]), "book": str(crow.get("book") or "unknown")}
            b.emit("hl_testnet_live_position_usd", crow.get("notional_usd"), help_text="Live Testnet signed position notional USD", labels=rl)
            b.emit(
                "hl_testnet_live_position_upnl_mark_usd",
                crow.get("unrealized_pnl_mark_usd"),
                help_text="Live Testnet per-coin unrealized PnL at mark USD",
                labels=rl,
            )
            b.emit(
                "hl_testnet_live_position_upnl_oracle_usd",
                crow.get("unrealized_pnl_oracle_usd"),
                help_text="Live Testnet per-coin unrealized PnL at oracle USD",
                labels=rl,
            )
            b.emit(
                "hl_testnet_live_position_mark_oracle_dev_pct",
                crow.get("mark_oracle_dev_pct"),
                help_text="Live Testnet per-coin mark/oracle - 1 deviation, percent",
                labels=rl,
            )
            b.emit("hl_testnet_live_position_orphan", bool(crow.get("orphan")), help_text="1 if the live Testnet position is an orphan", labels=rl)
    ctx.risk = risk


def collect_testnet_strategy_row(b: _PromBuilder, ctx: MetricsContext) -> None:
    """``testnet_alo_live`` strategy row (risk probe preferred over attribution when newer)."""
    attr = ctx.attr
    risk = ctx.risk
    testnet_hwm_val = ctx.testnet_hwm_val
    testnet_last_ok = ctx.testnet_last_ok
    testnet_frozen_disabled = ctx.testnet_frozen_disabled
    exp_open_pos = ctx.exp_open_pos
    _lb_fields = leaderboard_lookups(ctx)[0]
    if isinstance(attr, dict) or isinstance(risk, dict):
        attr_d = attr if isinstance(attr, dict) else {}
        attr_ms = _obs_ms(attr_d) if attr_d else None
        risk_ms = _obs_ms(risk) if isinstance(risk, dict) else None
        risk_newer = isinstance(risk, dict) and (
            not attr_d
            or (risk_ms is not None and (attr_ms is None or risk_ms > attr_ms))
            or (risk_ms is None and attr_ms is None)
        )
        eq_risk = _num(risk.get("equity_usd")) if (risk_newer and isinstance(risk, dict)) else None
        eq = eq_risk if eq_risk is not None else (_num(attr_d.get("equity_usd")) or 0.0)
        attr_net_pnl = _num(attr_d.get("net_attributed_pnl_usd")) or 0.0
        dep_sc = _num(attr_d.get("deposited_capital_usd"))
        if (dep_sc is None or dep_sc <= 0.0) and isinstance(risk, dict):
            dep_sc = _num(risk.get("capital_base_usd"))
        net_flow_attr = _num(attr_d.get("net_external_flow_usd"))
        if net_flow_attr is None and isinstance(risk, dict) and _num(risk.get("capital_base_usd")) is not None:
            net_flow_attr = _num(risk.get("capital_base_usd"))
        acct_ret = _num(attr_d.get("account_return_pct"))
        if dep_sc is not None and dep_sc > 0.0:
            sc = round(dep_sc, 4)
            if net_flow_attr is not None:
                net_pnl = round(eq - net_flow_attr, 4)
            elif acct_ret is not None and not risk_newer:
                net_pnl = round(sc * (acct_ret / 100.0), 4)
            elif acct_ret is not None and _num(attr_d.get("equity_usd")) is not None:
                implied_flow = (_num(attr_d.get("equity_usd")) or 0.0) - sc * (acct_ret / 100.0)
                net_pnl = round(eq - implied_flow, 4)
            else:
                net_pnl = round(eq - sc, 4)
            ret = round(net_pnl / sc * 100.0, 4) if (risk_newer or acct_ret is None) else round(acct_ret, 4)
        else:
            attr_eq = _num(attr_d.get("equity_usd"))
            base_eq = attr_eq if attr_eq is not None else eq
            sc = round(max(base_eq - attr_net_pnl, 1.0), 4)
            net_pnl = round(eq - sc, 4) if risk_newer else attr_net_pnl
            ret = round(net_pnl / sc * 100.0, 4) if (risk_newer or acct_ret is None) else round(acct_ret, 4)
        pos_cnt = (
            int(_num(risk.get("open_positions")) or 0)
            if (risk_newer and isinstance(risk, dict) and _num(risk.get("open_positions")) is not None)
            else int(_num(attr_d.get("open_positions_count")) or 0)
        )
        tot_notional = sum(abs(_num(c.get("position_usd")) or 0.0) for c in (attr_d.get("per_coin") or []) if isinstance(c, dict))
        lev_risk = _num(risk.get("gross_leverage")) if (risk_newer and isinstance(risk, dict)) else None
        lev_val = round(lev_risk, 4) if lev_risk is not None else (round(tot_notional / max(eq, 1.0), 3) if eq > 0 else 0.0)
        liq_w = len(attr_d.get("liq_warnings") or [])
        adl_w = len(attr_d.get("adl_warnings") or [])
        dd_risk = _num(risk.get("drawdown_pct")) if (risk_newer and isinstance(risk, dict)) else None
        if eq <= 0.0 and testnet_hwm_val is not None and testnet_hwm_val > 0.0:
            testnet_dd = 100.0
        elif dd_risk is not None:
            testnet_dd = round(max(0.0, dd_risk), 4)
        elif testnet_hwm_val is not None and testnet_hwm_val > 0.0:
            testnet_dd = round(max(0.0, (1.0 - eq / testnet_hwm_val) * 100.0), 4)
        else:
            testnet_dd = 0.0
        # The executor HWM is re-anchored after a drawdown flatten, so ``testnet_dd`` alone would
        # understate the historical maximum: prefer the probe's never-re-anchored peak tracker.
        peak_dd = _num(risk.get("drawdown_from_peak_pct")) if isinstance(risk, dict) else None
        all_time_dd = _num(risk.get("max_drawdown_pct")) if isinstance(risk, dict) else None
        testnet_cur_dd = round(max(testnet_dd, peak_dd), 4) if (peak_dd is not None and risk_newer) else testnet_dd
        testnet_max_dd = round(max(testnet_dd, testnet_cur_dd, all_time_dd or 0.0), 4)
        _, _, tn_sh90, tn_beta = _lb_fields("testnet_alo_live", ret)
        tn_share = (
            max(0.0, round(1.0 + ret / 100.0, 6))
            if (net_flow_attr is not None and dep_sc is not None and dep_sc > 0.0 and abs(net_flow_attr - dep_sc) > 1e-6)
            else (round(eq / sc, 6) if sc > 0 else 1.0)
        )
        tn_live_apr = 0.0
        if isinstance(risk, dict) and eq > 0:
            tn_carry_sum = 0.0
            for rc_item in risk.get("per_coin") or []:
                if not isinstance(rc_item, dict) or rc_item.get("funding_apr_pct") is None:
                    continue
                rc_szi = _num(rc_item.get("szi")) or 0.0
                rc_ntl = abs(_num(rc_item.get("notional_usd")) or 0.0)
                if abs(rc_szi) > 1e-12 and rc_ntl > 0:
                    dir_f = (-1.0 if rc_szi > 0 else 1.0) * (_num(rc_item.get("funding_apr_pct")) or 0.0)
                    tn_carry_sum += rc_ntl * dir_f
            tn_live_apr = round(tn_carry_sum / max(eq, 1.0), 2)
        exp_open_pos += pos_cnt
        _emit_strategy_row(
            b,
            strategy="testnet_alo_live",
            category="Live Testnet",
            mode="testnet",
            status_ok=bool(testnet_last_ok and liq_w == 0 and adl_w == 0),
            equity_usd=eq,
            starting_capital_usd=sc,
            return_pct=ret,
            net_return_pct=ret,
            net_pnl_usd=net_pnl,
            funding_pnl_usd=_num(attr_d.get("funding_pnl_usd")) or 0.0,
            costs_usd=abs(_num(attr_d.get("fees_usd")) or 0.0),
            live_apr_pct=tn_live_apr,
            open_positions=pos_cnt,
            leverage=lev_val,
            max_dd_pct=testnet_max_dd,
            share_price=tn_share,
            current_dd_pct=0.0 if testnet_frozen_disabled else testnet_cur_dd,
            sharpe_90d=tn_sh90,
            beta_btc=tn_beta,
        )
    ctx.exp_open_pos = exp_open_pos
