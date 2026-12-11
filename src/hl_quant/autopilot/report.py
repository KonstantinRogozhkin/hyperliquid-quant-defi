"""Markdown and Telegram rich-HTML Autopilot reports.

Extracted verbatim from ``hl_quant.hl_autopilot`` (now a re-export facade)."""

from __future__ import annotations

import html
from typing import Any


def format_autopilot_markdown(result: dict[str, Any]) -> str:
    st = result["state"]
    rt = st.get("risk_telemetry") or {}
    lines = [
        f"# Hyperliquid Neutral Autopilot — Master Portfolio ({st.get('observed_at_utc', '')})",
        "",
        f"- **Gross Equity:** `${st['gross_equity_usd']:,.2f}` (`{st['gross_return_pct']:+.4f}%` · Share `${st['gross_share_price']:.4f}`)",
        f"- **Net Equity (1% mgmt / 10% HWM perf):** `${st['net_equity_usd']:,.2f}` (`{st['net_return_pct']:+.4f}%` · Share `${st['net_share_price']:.4f}`)",
        f"- **Risk:** Leverage `{rt.get('gross_leverage', 0):.2f}x` (30D avg `{rt.get('leverage_30d_avg', 0):.2f}x` / max `{rt.get('leverage_30d_max', 0):.2f}x`) · "
        f"CTA Cap `{rt.get('directional_sleeve_pct', 0):.2f}%` (Net Dir `{rt.get('net_directional_exposure_pct', 0):+.2f}%`) · "
        f"Reserve `{rt.get('reserve_sleeve_pct', 0):.2f}%` · Max Drift `{rt.get('max_weight_drift_pct', 0):.2f}%`",
        "",
        "| Sleeve | Category | Target % | Actual % | Drift % | Allocation | Tick PnL |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for s in st.get("sleeves") or []:
        lines.append(
            f"| **{s['name']}** | {s['category']} | {s['target_weight_pct']:.2f}% | {s['actual_weight_pct']:.2f}% | "
            f"{s['drift_pct']:+.2f}% | ${s['allocation_usd']:,.2f} | ${s['tick_pnl_usd']:+.2f} |"
        )
    cta_assets = (st.get("cta_state") or {}).get("assets") or {}
    if cta_assets:
        lines += [
            "",
            "## Crisis-Alpha Directional CTA Sleeve (TSMOM 10d/20d/40d, <= 5% Cap)",
            "",
            "| Asset | Close | TSMOM Signal | Ann Vol | Weight |",
            "|---|---:|---:|---:|---:|",
        ]
        for c, a in sorted(cta_assets.items()):
            px_s = f"${a['last_close']:,.2f}" if a["last_close"] >= 10.0 else f"${a['last_close']:.4f}"
            lines.append(
                f"| **{c}** | {px_s} | {a['tsmom_signal']:+.3f} | "
                f"{a['ann_vol_pct']:.1f}% | {a['weight']:+.2f} |"
            )
    return "\n".join(lines) + "\n"


def format_autopilot_telegram_rich_html(result: dict[str, Any]) -> str:
    st = result["state"]
    rt = st.get("risk_telemetry") or {}
    return (
        f"<h1>🧭 Neutral Autopilot Master · {html.escape(str(st.get('observed_at_utc', '')))}</h1>"
        f"<p>Gross: <b>${st['gross_equity_usd']:,.2f}</b> ({st['gross_return_pct']:+.3f}%) · "
        f"Net HWM: <b>${st['net_equity_usd']:,.2f}</b> ({st['net_return_pct']:+.3f}%)</p>"
        f"<p>Lev: <b>{rt.get('gross_leverage', 0):.2f}x</b> · CTA: <b>{rt.get('directional_sleeve_pct', 0):.1f}%</b> "
        f"(dir {rt.get('net_directional_exposure_pct', 0):+.2f}%) · Reserve: <b>{rt.get('reserve_sleeve_pct', 0):.1f}%</b> · "
        f"Drift: {rt.get('max_weight_drift_pct', 0):.2f}%</p>"
    )
