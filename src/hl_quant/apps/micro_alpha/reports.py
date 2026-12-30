"""Markdown and Telegram reports of one tick."""

from __future__ import annotations

from datetime import datetime, timezone
import html
from typing import Any

from hl_quant.apps.micro_alpha.accounting import build_summary


def format_micro_alpha_paper_markdown(result: dict[str, Any]) -> str:
    st = result["state"]
    tk = result["tick"]
    sm = result.get("summary") or build_summary(st)
    ts = datetime.fromtimestamp(tk["ts_ms"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"# Micro-Alpha Paper Sleeve (:00 Settlement + H2 Bounce · {ts})",
        "",
        f"- **Equity:** `${sm['equity_usd']:,.2f}` (`{sm['return_pct']:+.3f}%` · Share `${sm['share_price']:.4f}` · MaxDD `{sm['max_dd_pct']:.2f}%`)",
        f"- **Open Orders/Positions:** `{sm['open_positions']}` · Leverage `{sm['leverage']:.2f}x` · Avg Unhedged Beta `${sm.get('avg_unhedged_beta_usd', 0.0):,.2f}`",
        f"- **Cumulative PnL:** `:00` Settlement `{sm['funding_pnl_usd']:+.2f}$` (Capture `{sm.get('settlement_capture_usd', 0.0):+.2f}$`, Hedge `{sm.get('hedge_pnl_usd', 0.0):+.2f}$`) + H2 Bounce `{st.get('cum_bounce_pnl_usd', 0.0):+.2f}$` + Tier-0 Reserve `{sm.get('reserve_yield_usd', 0.0):+.2f}$` (`{sm.get('reserve_apr_pct', 0.0):.2f}%` APR on `${sm.get('idle_cash_usd', 0.0):,.0f}`) - Costs `{sm['costs_usd']:.2f}$`",
        f"- **Activity:** Settlement Trades `{st.get('settlement_trades_count', 0)}` · Closed Bounces `{st.get('bounce_trades_count', 0)}`",
    ]
    if st.get("positions"):
        lines.extend(["", "| Coin | Status | Side | Wall ($M) | Limit Px | TP / SL | Net PnL |", "|---|---|---|---:|---:|---:|---:|"])
        for p in st["positions"].values():
            lines.append(
                f"| `{p['coin']}` | {p['status']} | {p['side']} | ${p['wall_usd']/1e6:.1f}M | "
                f"{p['limit_px']:.4f} | {p['tp_px']:.4f} / {p['sl_px']:.4f} | **{p['net_pnl_usd']:+.2f}$** |"
            )
    return "\n".join(lines) + "\n"


def format_micro_alpha_paper_telegram_rich_html(result: dict[str, Any]) -> str:
    st = result["state"]
    tk = result["tick"]
    sm = result.get("summary") or build_summary(st)
    ts = datetime.fromtimestamp(tk["ts_ms"] / 1000, tz=timezone.utc).strftime("%d.%m %H:%M UTC")
    dot = "🟢" if sm["return_pct"] >= 0 else "🔴"
    return (
        f"<h1>⚡ Micro-Alpha Paper (:00 + H2 Bounce) · {html.escape(ts)}</h1>"
        f"<p>{dot} <b>Equity:</b> ${sm['equity_usd']:,.2f} ({sm['return_pct']:+.3f}%)<br>"
        f"<b>Positions:</b> {sm['open_positions']} · Settlement {sm['funding_pnl_usd']:+.2f}$ · Costs -{sm['costs_usd']:.2f}$</p>"
    )
