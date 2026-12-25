"""Telegram summary of one Testnet executor cycle.

Moved verbatim from ``hl_testnet_executor``, which re-exports it.
"""

from __future__ import annotations

from datetime import datetime, timezone
import html
from typing import Any

from hl_quant.execution.order_replies import extract_hl_order_statuses
from hl_quant.risk.violations import AccountSnapshot


def format_testnet_telegram_rich_html(
    account: AccountSnapshot,
    result: dict[str, Any],
    bbo: dict[str, tuple[float, float, int]],
    *,
    hwm_usd: float,
) -> str:
    """Format a plain-Russian Telegram Rich HTML table for a live Hyperliquid Testnet cycle."""
    dt = datetime.now(tz=timezone.utc)
    date_str = dt.strftime("%d.%m.%Y")
    time_str = dt.strftime("%H:%M UTC")
    dd_pct = (1.0 - account.equity_usd / hwm_usd) * 100.0 if hwm_usd > 0 else 0.0
    status = str(result.get("status", "ok"))
    status_icon = "🟢" if status == "ok" else "🛑"

    parts = [
        f"<h1>🧪 Hyperliquid Testnet · {html.escape(date_str)}</h1>",
        (
            f"<p>{status_icon} <b>Баланс Testnet:</b> ${account.equity_usd:,.2f} "
            f"(пик ${hwm_usd:,.2f}, просадка {dd_pct:.2f}%)<br>"
            f"<b>Цикл ({html.escape(time_str)}):</b> отменено {int(result.get('cancelled_count', 0))} · "
            f"выставлено ALO: <b>{int(result.get('placed_count', 0))}</b> "
            f"(на ${float(result.get('total_notional_usd', 0.0)):,.0f})</p>"
        ),
    ]
    if result.get("violations"):
        parts.append(f"<p><b>⚠️ Kill-switch:</b> {html.escape(', '.join(result['violations']))}</p>")
        derisk_txt = {
            "flatten": "закрытие всех позиций (reduce-only)",
            "reduce_only": "только сокращение позиций (reduce-only)",
            "orphan_unwind_only": "закрытие позиций без стакана по oracle (reduce-only)",
        }.get(str(result.get("derisk_mode") or ""))
        if derisk_txt:
            parts.append(f"<p><b>🛡 Снижение риска:</b> {html.escape(derisk_txt)}</p>")
    if result.get("skipped_unquoted_coins"):
        parts.append(
            f"<p><b>ℹ️ Пропущены (пустой стакан Testnet):</b> "
            f"{html.escape(', '.join(result['skipped_unquoted_coins']))}</p>"
        )
    if result.get("thin_book_blocked_coins"):
        parts.append(
            f"<p><b>🛡 Блок тонкого стакана (спред/глубина):</b> "
            f"{html.escape(', '.join(result['thin_book_blocked_coins']))}</p>"
        )

    orders = result.get("orders") or []
    if orders:
        rows = [
            "<tr>"
            '<th align="left">Монета</th>'
            '<th align="left">Ордер ALO</th>'
            '<th align="right">Сумма</th>'
            '<th align="right">Цена</th>'
            '<th align="left">Статус</th>'
            "</tr>"
        ]
        for rec in orders[:12]:
            o = rec.get("order") or rec
            side_txt = "🟢 Купить" if o.get("side") == "buy" else "🔴 Продать"
            resp = rec.get("response") or {}
            st_txt = str(resp.get("status", rec.get("status", "ok"))) if isinstance(resp, dict) else str(resp)
            if isinstance(resp, dict):
                statuses, err_msg = extract_hl_order_statuses(resp)
                if err_msg is not None:
                    st_txt = f"err: {err_msg[:60]}"
                elif statuses and isinstance(statuses[0], dict):
                    st_txt = next(iter(statuses[0].keys()))
            rows.append(
                "<tr>"
                f'<td align="left"><b>{html.escape(str(o.get("coin", "")))}</b></td>'
                f'<td align="left">{html.escape(side_txt)}</td>'
                f'<td align="right">${float(o.get("notional_usd", 0.0)):,.0f}</td>'
                f'<td align="right">${float(o.get("limit_px", 0.0)):,.4g}</td>'
                f'<td align="left">{html.escape(st_txt)}</td>'
                "</tr>"
            )
        parts.append('<table bordered striped>' + "".join(rows) + "</table>")

    parts.append("<footer>Hyperliquid Testnet (mock USDC) · post-only ALO · реальные деньги не используются</footer>")
    return "".join(parts)
