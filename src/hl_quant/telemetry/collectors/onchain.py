"""On-chain events (H2/H4/H5/H6), HLP vault, Pendle Boros fixed-funding markets and HyperEVM Chain 999."""

from __future__ import annotations

from hl_quant.telemetry.core import MetricsContext, _num, _PromBuilder


def collect_onchain_hlp_boros_hyperevm(b: _PromBuilder, ctx: MetricsContext) -> None:
    """7. On-chain events, HLP vault TVL/PnL, Boros markets and HyperEVM chain/arb gauges."""
    overview = ctx.overview
    ev = overview.get("onchain_events")
    hlp_tvl_val: float | None = None
    if isinstance(ev, dict):
        hlp_tvl_val = _num(ev.get("hlp_tvl_usd"))
        b.emit("hl_hlp_tvl_usd", hlp_tvl_val, help_text="HLP Vault TVL USD")
        mm_pnl = ev.get("hlp_mm_pnl")
        if isinstance(mm_pnl, dict):
            b.emit("hl_hlp_cum_pnl_usd", mm_pnl.get("hlp_cum_pnl_usd"), help_text="Deposit-clean HLP cumulative all-time PnL USD")
            b.emit("hl_hlp_pnl_delta_usd", mm_pnl.get("hlp_pnl_delta_usd"), help_text="HLP PnL delta since previous 15m tick USD")
        alerts_cnt = ev.get("alerts_count")
        if isinstance(alerts_cnt, dict):
            for hyp, cnt in alerts_cnt.items():
                b.emit("hl_onchain_alerts_active", cnt, help_text="Active on-chain alerts by hypothesis", labels={"hypothesis": hyp})
        tot_logged = ev.get("total_logged")
        if isinstance(tot_logged, dict):
            for hyp, cnt in tot_logged.items():
                b.emit(
                    "hl_onchain_events_logged_total",
                    cnt,
                    metric_type="counter",
                    help_text="Total logged on-chain events by hypothesis",
                    labels={"hypothesis": hyp},
                )
        for row in ev.get("h2_events") or []:
            if not isinstance(row, dict) or not row.get("coin"):
                continue
            hlbl = {"coin": row["coin"]}
            b.emit("hl_onchain_h2_liq_0_5_usd", row.get("total_0_5_usd"), help_text="Whale liquidation wall 0-5% from mark USD", labels=hlbl)
            b.emit("hl_onchain_h2_liq_0_10_usd", row.get("total_0_10_usd"), help_text="Whale liquidation wall 0-10% from mark USD", labels=hlbl)
            b.emit("hl_onchain_h2_nearest_wall_pct", row.get("nearest_wall_pct"), help_text="Distance to nearest whale liquidation wall %", labels=hlbl)

    boros = overview.get("boros")
    if isinstance(boros, dict):
        b.emit("hl_boros_active_markets", boros.get("active_markets_count"), help_text="Active Pendle Boros fixed-funding markets")
        b.emit("hl_boros_hl_spread_markets", boros.get("hl_and_spread_count"), help_text="Active Hyperliquid & Spread Boros markets")
        boros_markets = [m for m in (boros.get("markets") or []) if isinstance(m, dict) and m.get("symbol")]
        # Stable series set across scrapes: order by market_id before capping the cardinality.
        boros_markets.sort(key=lambda m: (str(m.get("underlying") or ""), int(_num(m.get("market_id")) or 0)))
        for m in boros_markets[:24]:
            # Several Boros markets share `symbol` (e.g. different collateral); `market_id` keeps them distinct.
            blbl = {
                "market_id": str(int(_num(m.get("market_id")) or 0)),
                "symbol": str(m["symbol"]),
                "underlying": str(m.get("underlying") or ""),
            }
            b.emit("hl_boros_fixed_bid_apr_pct", m.get("best_bid_apr_pct"), help_text="Pendle Boros fixed-funding bid APR %", labels=blbl)
            b.emit("hl_boros_fixed_minus_float_pct", m.get("fixed_minus_float_bid_pct"), help_text="Pendle Boros fixed minus floating APR spread %", labels=blbl)
            b.emit("hl_boros_days_to_maturity", m.get("days_to_maturity"), help_text="Pendle Boros days to maturity", labels=blbl)

    hevm = overview.get("hyperevm")
    if isinstance(hevm, dict):
        ch = hevm.get("chain") or {}
        if isinstance(ch, dict):
            b.emit("hl_hyperevm_block_number", ch.get("block_number"), help_text="Latest HyperEVM Chain 999 block number")
            b.emit("hl_hyperevm_usdt0_peg_discount_bps", ch.get("usdt0_peg_discount_bps"), help_text="HyperEVM USDT0/USDC peg discount bps")
        l1_oracles = [x for x in (hevm.get("l1_read_oracles") or []) if isinstance(x, dict)]
        drifts = [abs(_num(x.get("drift_bps")) or 0.0) for x in l1_oracles if _num(x.get("drift_bps")) is not None]
        if drifts:
            b.emit("hl_hyperevm_l1_read_max_drift_bps", max(drifts), help_text="Max L1Read precompile vs HyperCore mark drift bps")
        evm_arbs = [x for x in (hevm.get("evm_arb") or []) if isinstance(x, dict)]
        b.emit(
            "hl_hyperevm_executable_arbs",
            sum(1 for x in evm_arbs if bool(x.get("executable"))),
            help_text="Executable peg-adjusted HyperEVM vs HyperCore arbs",
        )
    ctx.hlp_tvl_val = hlp_tvl_val
