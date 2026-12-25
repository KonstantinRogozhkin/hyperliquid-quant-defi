"""Markdown and Telegram HTML summaries of one HIP-3 paper tick."""

from __future__ import annotations

from datetime import datetime, timezone
import html
from typing import Any


def format_hip3_paper_markdown(result: dict[str, Any]) -> str:
    st = result["state"]
    tk = result["tick"]
    gs = result.get("gated_stats") or {}
    ts = st.get("observed_at_utc") or datetime.fromtimestamp(tk["ts_ms"] / 1000, tz=timezone.utc).strftime(
        "%Y-%m-%d %H:%M UTC"
    )
    lines = [
        f"# HIP-3 Cross-Builder Split-Margin Paper Tracker ({ts})",
        "",
        f"- **Баланс Paper:** **${st['equity_usd']:,.2f}** (`{st['return_pct']:+.3f}%` от ${st['starting_capital_usd']:,.0f}) · сессия NY `{st.get('ny_session', '')}`",
        f"- **Split-маржа (независимые DEX):** залочено `${st['margin_locked_usd']:,.0f}` (`{st['margin_utilization_pct']:.1f}%`) · активных пар: **{tk['active_pairs']}** (gross `${tk['gross_notional_usd']:,.0f}`)",
        f"- **Накопленный PnL:** Funding `{st['cum_funding_usd']:+.2f}$` + Basis MTM `{st['cum_basis_mtm_usd']:+.2f}$` − L2/Fees `{st['cum_costs_usd']:.2f}$`",
        f"- **Фильтры на тике:** oracle `{gs.get('skipped_oracle', 0)}`, streak `{gs.get('skipped_streak', 0)}`, L2 slip `{gs.get('skipped_l2_slip', 0)}`, payback `{gs.get('skipped_payback', 0)}` · закрыто пар `{st['closed_pairs_count']}`, окупивших вход `{st['payback_achieved_count']}`",
        "",
        "## Активные HIP-3 пары (Zero-Bridge Split-Margin)",
        "",
        "| Тикер | Ноги | Режим | Номинал/ногу | Live APR | Oracle Div | L2 Slip | Часов | Funding | Basis MTM | Net PnL |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in sorted(st["positions"].values(), key=lambda x: -float(x["live_spread_apr_pct"])):
        mode_tag = ("⚡GM" if p.get("both_growth_mode") else "Std") + (
            " · Iso" if p.get("any_only_isolated") else " · Cross"
        )
        lines.append(
            f"| **{p['base_symbol']}** | `S {p['short_symbol']} / L {p['long_symbol']}` | {mode_tag} | "
            f"${p['leg_notional_usd']:,.0f} | **{p['live_spread_apr_pct']:+.1f}%** | "
            f"{p['live_oracle_div_bps']:.1f} б.п. | {p['entry_l2_slip_bps']:.1f} б.п. | {p['hours_held']:.1f}ч | "
            f"{p['cum_funding_usd']:+.2f}$ | {p['cum_basis_mtm_usd']:+.2f}$ | **{p['net_pnl_usd']:+.2f}$** |"
        )
    for p in st["positions"].values():
        if "venue_silent_hours" in p:
            lines.append(f"\n⚠️ **{p['base_symbol']}**: одна площадка не отвечает `{p['venue_silent_hours']:.1f}ч`, цена второй ноги оценочная")
    if not st["positions"]:
        lines.append("| — | Нет активных пар (ожидание clean_streak ≥ 2) | — | — | — | — | — | — | — | — | — |")
    return "\n".join(lines) + "\n"


def format_hip3_paper_telegram_rich_html(result: dict[str, Any]) -> str:
    st = result["state"]
    tk = result["tick"]
    dt = datetime.fromtimestamp(tk["ts_ms"] / 1000, tz=timezone.utc)
    date_str = dt.strftime("%d.%m.%Y")
    time_str = dt.strftime("%H:%M UTC")
    ret_pct = float(st.get("return_pct", 0.0))
    dot = "🟢" if ret_pct >= 0 else "🔴"

    parts = [
        f"<h1>🏛️ HIP-3 Split-Margin Paper · {html.escape(date_str)}</h1>",
        (
            f"<p>{dot} <b>Депозит ({html.escape(time_str)}):</b> ${st['equity_usd']:,.2f} ({ret_pct:+.3f}%) · "
            f"<b>Маржа:</b> ${st['margin_locked_usd']:,.0f} ({st['margin_utilization_pct']:.1f}%)<br>"
            f"<b>Пар:</b> {tk['active_pairs']} · Funding {st['cum_funding_usd']:+.2f}$ · "
            f"Basis {st['cum_basis_mtm_usd']:+.2f}$ · L2/Fees −{st['cum_costs_usd']:.2f}$</p>"
        ),
    ]
    if st["positions"]:
        rows = [
            "<tr>"
            '<th align="left">Тикер / Ноги</th>'
            '<th align="left">Режим</th>'
            '<th align="right">Live APR</th>'
            '<th align="right">Oracle</th>'
            '<th align="right">Net PnL</th>'
            "</tr>"
        ]
        for p in sorted(st["positions"].values(), key=lambda x: -float(x["live_spread_apr_pct"])):
            mode = ("⚡GM/" if p.get("both_growth_mode") else "Std/") + (
                "Iso" if p.get("any_only_isolated") else "Cross"
            )
            p_dot = "🟢" if float(p["net_pnl_usd"]) >= 0 else "🔴"
            rows.append(
                "<tr>"
                f'<td align="left"><b>{html.escape(str(p["base_symbol"]))}</b> ({html.escape(str(p["short_dex"]))}/{html.escape(str(p["long_dex"]))})</td>'
                f'<td align="left">{html.escape(mode)}</td>'
                f'<td align="right"><b>{p["live_spread_apr_pct"]:+.1f}%</b></td>'
                f'<td align="right">{p["live_oracle_div_bps"]:.1f} б.п.</td>'
                f'<td align="right">{p_dot} {p["net_pnl_usd"]:+.2f}$</td>'
                "</tr>"
            )
        parts.append('<table bordered striped>' + "".join(rows) + "</table>")

    parts.append("<footer>Read-only HIP-3 L2 Paper: Zero-Bridge Growth Mode · Split-Margin · Oracle Div ≤ 15 б.п.</footer>")
    return "".join(parts)
