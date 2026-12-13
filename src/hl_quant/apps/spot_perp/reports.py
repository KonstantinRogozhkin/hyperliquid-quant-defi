from __future__ import annotations

import html
from typing import Any

from hl_quant.alpha.carry.spot_perp.models import SpotPerpScanSnapshot

# --------------------------------------------------------------------------- Formatting


def format_spot_perp_scan_markdown(snap: SpotPerpScanSnapshot) -> str:
    elig = [o for o in snap.opportunities if o.eligible]
    lines = [
        f"# HyperCore Native Spot + Perp Funding Arb Scan ({snap.observed_at_utc})",
        "",
        f"- **Matched Pairs:** `{len(snap.opportunities)}` (`{len(elig)}` eligible) · "
        f"**Target Clip:** `${snap.clip_usd:,.0f}` · **Perp Lev:** `{snap.target_perp_leverage:.1f}x` · "
        f"**Fee Mode:** `{'Maker ALO' if snap.use_maker_fees else 'Taker'}`",
        f"- **HLP Reserve Benchmark (10% sleeve):** **`{snap.hlp_apr_pct:+.2f}%` APR** (TVL `${snap.hlp_tvl_usd / 1e6:,.2f}M`)",
        "",
        "| Pair (Spot -> Perp) | Tier | Spot Vol | Perp APR | Net Dep APR | Exec Basis | L2 Slip | Payback | Boros Fix | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for o in snap.opportunities[:20]:
        proxy_tag = " [proxy]" if o.is_proxy_hedge else ""
        basis_s = f"{o.exec_basis_bps:+.1f} bps" if o.exec_basis_bps is not None else f"{o.mark_basis_bps:+.1f} (m)"
        slip_s = f"{o.entry_l2_slip_bps:.1f} bps" if o.entry_l2_slip_bps is not None else "—"
        pb_s = f"{o.payback_hours:.0f}h" if o.payback_hours is not None else "—"
        bor_s = f"{o.boros_fixed_apr_pct:+.2f}%" if o.boros_fixed_apr_pct is not None else "—"
        st_s = "✅ ELIGIBLE" if o.eligible else f"⏸ {o.reject_reason}"
        lines.append(
            f"| **{o.spot_token} -> {o.base_symbol}** (`{o.spot_pair}`){proxy_tag} | {o.asset_tier} | "
            f"${o.spot_day_vol_usd / 1e6:.2f}M | {o.funding_apr_pct:+.2f}% | **{o.net_deposit_apr_pct:+.2f}%** | "
            f"{basis_s} | {slip_s} | {pb_s} | {bor_s} | {st_s} |"
        )
    return "\n".join(lines) + "\n"


def format_spot_perp_paper_markdown(result: dict[str, Any]) -> str:
    st = result["state"]
    rt = st.get("risk_telemetry") or {}
    positions = list((st.get("positions") or {}).values())
    lines = [
        f"# HyperCore Spot + Perp + 10% HLP Paper Ledger ({st.get('observed_at_utc', '')})",
        "",
        f"- **Equity:** `${st['equity_usd']:,.2f}` (`{st['return_pct']:+.4f}%` · Share `${st['share_price']:.4f}`)",
        f"- **Blended Portfolio APR:** **`{st.get('blended_portfolio_apr_pct', 0.0):+.2f}%`** · "
        f"**HLP Reserve:** `${st['hlp_reserve_usd']:,.2f}` (`{st.get('hlp_reserve_share_pct', 0.0):.1f}%` @ `{st['hlp_apr_pct']:+.2f}%`) · "
        f"**Free Cash:** `${st['free_cash_usd']:,.2f}`",
        f"- **PnL Attribution:** Funding `${st['cum_funding_usd']:+.2f}` · HLP `${st['cum_hlp_yield_usd']:+.2f}` · "
        f"Basis MTM `${st['cum_basis_mtm_usd']:+.2f}` · Costs `-${st['cum_costs_usd']:.2f}`",
        f"- **Risk Telemetry:** Leverage `{rt.get('gross_leverage', 0):.2f}x` "
        f"(30D avg `{rt.get('leverage_30d_avg', 0):.2f}x` / max `{rt.get('leverage_30d_max', 0):.2f}x`) · "
        f"Net Delta `{rt.get('net_delta_pct', 0):+.3f}%` · Min Perp Liq Dist `{rt.get('min_perp_liq_distance_pct', 100):.1f}%`",
        "",
    ]
    if positions:
        lines += [
            "| Asset | Spot Pair | Tier | Notional | Perp Lev | Live APR | Funding PnL | Net PnL | Hours |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for p in sorted(positions, key=lambda x: -float(x.get("perp_notional_usd", 0.0))):
            lines.append(
                f"| **{p['base_symbol']}** ({p['spot_token']}) | `{p['spot_pair']}` | {p['asset_tier']} | "
                f"${p['perp_notional_usd']:,.0f} | {p['effective_perp_leverage']:.2f}x | "
                f"{p['live_funding_apr_pct']:+.2f}% | ${p['cum_funding_usd']:+.2f} | "
                f"${p['net_pnl_usd']:+.2f} | {p['hours_held']:.1f}h |"
            )
    else:
        lines.append("_No open Spot+Perp slots yet (waiting for clean persistence streak or eligible funding)._")
    return "\n".join(lines) + "\n"


def format_spot_perp_paper_telegram_rich_html(result: dict[str, Any]) -> str:
    st = result["state"]
    rt = st.get("risk_telemetry") or {}
    pos_cnt = len(st.get("positions") or {})
    return (
        f"<h1>⚡ HyperCore Spot+Perp + 10% HLP · {html.escape(str(st.get('observed_at_utc', '')))}</h1>"
        f"<p>Equity: <b>${st['equity_usd']:,.2f}</b> ({st['return_pct']:+.3f}%) · "
        f"Blended APR: <b>{st.get('blended_portfolio_apr_pct', 0.0):+.2f}%</b> · "
        f"Slots: <b>{pos_cnt}</b> · HLP: <b>${st['hlp_reserve_usd']:,.0f}</b> ({st['hlp_apr_pct']:+.1f}%)</p>"
        f"<p>Leverage: <b>{rt.get('gross_leverage', 0):.2f}x</b> (30D max {rt.get('leverage_30d_max', 0):.2f}x) · "
        f"Delta: {rt.get('net_delta_pct', 0):+.3f}% · Funding ${st['cum_funding_usd']:+.2f} · HLP ${st['cum_hlp_yield_usd']:+.2f}</p>"
    )
