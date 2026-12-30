"""The daily Telegram digest of the payback report."""

from __future__ import annotations

from typing import Any

from hl_quant.analytics.payback.rows import _fmt_signed_usd
from hl_quant.common.num import lenient_float as _sf


def format_payback_telegram_digest(
    payback_payload: dict[str, Any],
    overview: dict[str, Any] | None = None,
) -> str:
    """Format concise daily HTML Telegram digest summarizing capital trajectory & payback speed."""
    import html as _html

    gen = str(payback_payload.get("generated_at_utc") or "")
    strategies = payback_payload.get("strategies") or []
    ap = next((s for s in strategies if s.get("strategy_id") == "autopilot"), strategies[0] if strategies else {})
    closed_sum = payback_payload.get("closed_summary") or []
    churn_list = payback_payload.get("churn_detectors") or []
    tn_ch = next((c for c in churn_list if c.get("strategy_id") == "testnet_alo_live"), None)

    ap_eq = _sf(ap.get("current_equity_usd"), 0.0)
    ap_start = _sf(ap.get("starting_capital_usd"), 250_000.0)
    ap_gap = _sf(ap.get("breakeven_required_usd"), 0.0)
    ap_pace = _sf(ap.get("net_carry_per_day_usd"), 0.0)
    ap_res = _sf(ap.get("reserve_notional_usd"), 0.0)
    ap_status = str(ap.get("status_ru") or "—")

    tot_closed = sum(int(_sf(c.get("closed_count"), 0.0)) for c in closed_sum if c.get("strategy_id") != "testnet_alo_live")
    tot_paid = sum(int(_sf(c.get("paid_back_count"), 0.0)) for c in closed_sum if c.get("strategy_id") != "testnet_alo_live")
    hit_str = f"{tot_paid}/{tot_closed} ({tot_paid / tot_closed * 100.0:.0f}%)" if tot_closed > 0 else "0/0"

    parts = [
        f"<h1>💰 Окупаемость и капитал · {_html.escape(gen)}</h1>",
        (
            f"<p><b>Автопилот (${ap_start:,.0f}):</b> <b>${ap_eq:,.2f}</b> · "
            + (f"до нуля <b>+${ap_gap:,.2f}</b>" if ap_gap > 0.01 else f"плюс <b>+${_sf(ap.get('profit_above_start_usd'), 0.0):,.2f}</b>")
            + f"<br><b>Чистая скорость:</b> <b>{_fmt_signed_usd(ap_pace)}/день</b> · {_html.escape(ap_status)}"
            + f"<br><b>Резервы:</b> ${ap_res:,.0f} · <b>Окупаемость закрытых пар:</b> {hit_str}</p>"
        ),
    ]
    rows = [
        "<tr><th align='left'>Портфель</th><th align='right'>Баланс</th><th align='right'>Ход $/дн</th><th align='left'>Статус</th></tr>"
    ]
    for st in strategies:
        lbl = _html.escape(str(st.get("label_ru") or st.get("strategy_id") or ""))
        eq_v = _sf(st.get("current_equity_usd"), 0.0)
        pace_v = _sf(st.get("net_carry_per_day_usd"), 0.0)
        st_txt = _html.escape(str(st.get("status_ru") or "—"))
        rows.append(
            f"<tr><td align='left'><b>{lbl}</b></td>"
            f"<td align='right'>${eq_v:,.2f}</td>"
            f"<td align='right'>{_fmt_signed_usd(pace_v)}</td>"
            f"<td align='left'>{st_txt}</td></tr>"
        )
    parts.append("<table bordered striped>" + "".join(rows) + "</table>")

    blocked = (tn_ch or {}).get("recent_blocked_coins") or []
    alerts = ((overview or {}).get("onchain_events") or {}).get("active_alert_keys") or []
    footer_bits: list[str] = []
    if blocked:
        footer_bits.append(f"🛡 Testnet отсек тонкий стакан: <code>{_html.escape(', '.join(str(x) for x in blocked))}</code>")
    if alerts:
        footer_bits.append(f"⚡ On-chain алерты: <code>{_html.escape(', '.join(str(x) for x in alerts))}</code>")
    if footer_bits:
        parts.append("<p>" + " · ".join(footer_bits) + "</p>")
    return "\n".join(parts)
