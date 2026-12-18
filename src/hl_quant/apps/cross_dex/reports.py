"""Cross-DEX paper tick reports: Markdown and Telegram rich HTML."""

from __future__ import annotations

from datetime import datetime, timezone
import html
from typing import Any


def format_cross_dex_paper_markdown(result: dict[str, Any]) -> str:
    st = result["state"]
    tk = result["tick"]
    gs = result.get("gated_stats") or {}
    ts = datetime.fromtimestamp(tk["ts_ms"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    start_cap = float(st["starting_capital_usd"])
    ret_pct = (float(st["equity_usd"]) / start_cap - 1.0) * 100.0 if start_cap > 0 else 0.0
    lines = [
        f"# Cross-DEX Paper Tracker v2 · Hyperliquid × Lighter × Extended ({ts})",
        "",
        f"- **Баланс Paper:** **${st['equity_usd']:,.2f}** (`{ret_pct:+.3f}%` от ${start_cap:,.0f}) · активных пар: **{tk['active_pairs']}** (gross `${tk['gross_notional_usd']:,.0f}`)",
        f"- **Накопленный PnL:** Funding `{st['cum_funding_usd']:+.2f}$` + Basis MTM `{st['cum_basis_mtm_usd']:+.2f}$` − L2/Fees `{st['cum_costs_usd']:.2f}$`",
        f"- **Фильтры v2 на тике:** отсеяно персистентностью `{gs.get('skipped_persistence', 0)}`, L2-слипом `>5 б.п.` `{gs.get('skipped_l2_slip', 0)}`, базисом `{gs.get('skipped_basis', 0)}` · активных серий спреда: `{len(st.get('spread_streaks') or {})}`",
        f"- **Статистика персистентности:** закрыто пар `{st['closed_pairs_count']}`, окупивших вход: `{st['payback_achieved_count']}`",
        "",
        "## Активные дельта-нейтральные пары (HL × Lighter × Extended)",
        "",
        "| Монета | Площадка / Тип | Направление | Live APR | L2 Slip | Exec Basis | Окуп. | Часов | Funding | Basis MTM | Net PnL |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in sorted(st["positions"].values(), key=lambda x: -float(x["live_spread_apr_pct"])):
        dex_tag = str(p.get("other_dex") or "lighter")
        mode_tag = "H1-Combo" if p.get("entry_type") == "basis_carry_combo" else "Carry"
        eb = p.get("entry_exec_basis_bps")
        eb_txt = f"{float(eb):+.1f} б.п." if eb is not None else "—"
        lines.append(
            f"| **{p['coin']}** | `{dex_tag}` · {mode_tag} | {p['direction']} | **{p['live_spread_apr_pct']:+.1f}%** | "
            f"{p['entry_l2_slip_bps']:.1f} б.п. | {eb_txt} | {p['entry_breakeven_hours']:.0f}ч | {p['hours_held']:.1f}ч | "
            f"{p['cum_funding_usd']:+.2f}$ | {p['cum_basis_mtm_usd']:+.2f}$ | **{p['net_pnl_usd']:+.2f}$** |"
        )
    return "\n".join(lines) + "\n"


def format_cross_dex_paper_telegram_rich_html(result: dict[str, Any]) -> str:
    st = result["state"]
    tk = result["tick"]
    dt = datetime.fromtimestamp(tk["ts_ms"] / 1000, tz=timezone.utc)
    date_str = dt.strftime("%d.%m.%Y")
    time_str = dt.strftime("%H:%M UTC")
    start_cap = float(st["starting_capital_usd"])
    ret_pct = (float(st["equity_usd"]) / start_cap - 1.0) * 100.0 if start_cap > 0 else 0.0
    dot = "🟢" if ret_pct >= 0 else "🔴"

    parts = [
        f"<h1>🔀 Cross-DEX Paper v2 (HL × Lighter × Extended) · {html.escape(date_str)}</h1>",
        (
            f"<p>{dot} <b>Депозит Paper ({html.escape(time_str)}):</b> ${st['equity_usd']:,.2f} ({ret_pct:+.3f}%)<br>"
            f"<b>Активных пар:</b> {tk['active_pairs']} · Funding {st['cum_funding_usd']:+.2f}$ · "
            f"Basis {st['cum_basis_mtm_usd']:+.2f}$ · L2/Fees −{st['cum_costs_usd']:.2f}$</p>"
        ),
    ]
    if st["positions"]:
        rows = [
            "<tr>"
            '<th align="left">Монета</th>'
            '<th align="left">Пара / Тип</th>'
            '<th align="right">Спред APR</th>'
            '<th align="right">Slip L2</th>'
            '<th align="right">Net PnL</th>'
            "</tr>"
        ]
        for p in sorted(st["positions"].values(), key=lambda x: -float(x["live_spread_apr_pct"])):
            dex_s = {
                "extended": "EXT",
                "paradex": "PDX",
                "dydx": "DYDX",
                "aster": "AST",
                "variational": "VAR",
                "grvt": "GRVT",
                "lighter": "LT",
            }.get(str(p.get("other_dex") or "lighter").lower(), str(p.get("other_dex") or "LT").upper()[:4])
            short_dir = f"Шорт HL / Лонг {dex_s}" if float(p["hl_sign"]) < 0 else f"Лонг HL / Шорт {dex_s}"
            if p.get("entry_type") == "basis_carry_combo":
                short_dir += " (H1)"
            p_dot = "🟢" if float(p["net_pnl_usd"]) >= 0 else "🔴"
            rows.append(
                "<tr>"
                f'<td align="left"><b>{html.escape(p["coin"])}</b></td>'
                f'<td align="left">{html.escape(short_dir)}</td>'
                f'<td align="right"><b>{p["live_spread_apr_pct"]:+.1f}%</b></td>'
                f'<td align="right">{p["entry_l2_slip_bps"]:.1f} б.п.</td>'
                f'<td align="right">{p_dot} {p["net_pnl_usd"]:+.2f}$</td>'
                "</tr>"
            )
        parts.append('<table bordered striped>' + "".join(rows) + "</table>")

    parts.append("<footer>Read-only L2 v2: Persistence Gate + Slip ≤ 5 б.п. + H1 Basis+Carry (HL × Lighter × Extended)</footer>")
    return "".join(parts)
