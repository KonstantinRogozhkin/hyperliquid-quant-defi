"""Russian Telegram Rich HTML formatter for the unified 4-system daily digest."""

from __future__ import annotations

import html
from typing import Any


def _fmt_usd(value: Any) -> str:
    try:
        num = float(value or 0.0)
    except (TypeError, ValueError):
        return "$0"
    sign = "-" if num < 0 else ""
    return f"{sign}${abs(num):,.0f}".replace(",", "\u202f")


def _fmt_opt_score(value: Any, *, digits: int = 4) -> str:
    if value is None:
        return "—"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{num:+.{digits}f}"


def _format_nmr_section(sec: dict[str, Any]) -> str:
    if sec.get("status") != "ok":
        return "<li><b>🛡 Counter-NMR Hedge:</b> журнал ещё не инициализирован</li>"
    days = float(sec.get("days_tracked") or 0.0)
    gate = int(sec.get("forward_gate_days") or 30)
    ready = " ✅" if sec.get("gate_ready") else ""
    f24 = float(sec.get("nmr_funding_24h_apr_pct") or 0.0)
    bb_eq = _fmt_usd(sec.get("bybit_eq_usd"))
    hl_eq = _fmt_usd(sec.get("hl_eq_usd"))
    if sec.get("nmr_proxy_active"):
        pq = sec.get("nmr_proxy_targets_short_qty") or {}
        active_proxy = [k for k, v in pq.items() if float(v or 0.0) > 0.0] if isinstance(pq, dict) else []
        layer1 = f"прокси ({', '.join(active_proxy) if active_proxy else 'кэш'})"
    else:
        q = float(sec.get("nmr_target_short_qty") or 0.0)
        liq = sec.get("nmr_squeeze_mult_to_liq")
        liq_txt = f", ликв. {float(liq):.2f}×" if liq is not None else ""
        layer1 = f"NMRUSDT -{q:.1f}{liq_txt}"
    bear = str(sec.get("bear_regime") or "OFF")
    breadth = int(sec.get("bear_breadth_count") or 0)
    bear_usd = _fmt_usd(sec.get("bear_notional_usd"))
    liq_bars = int(sec.get("liquidated_bars_total") or 0)
    liq_warn = f" · 🚨 ликвидаций: {liq_bars}" if liq_bars > 0 else ""
    return (
        f"<li><b>🛡 Counter-NMR Hedge:</b> день {days:.1f}/{gate}{ready} · "
        f"Layer 1: {html.escape(layer1)} (f24 {f24:+.1f}% APR) · "
        f"Bybit {bb_eq} / HL {hl_eq} · "
        f"Bear CTA: <code>{html.escape(bear)}</code> ({breadth}/3, {bear_usd}){liq_warn}</li>"
    )


def _format_allora_section(sec: dict[str, Any]) -> str:
    st = str(sec.get("status") or "unconfigured")
    hours = float(sec.get("window_hours") or 24.0)
    hours_lbl = f"{int(hours)}ч" if hours.is_integer() else f"{hours:.1f}ч"
    if st == "unconfigured":
        return f"<li><b>⚡ Allora 15m Vol ({hours_lbl}):</b> не задан <code>HL_ALLORA_WATCH_ADDRESSES</code></li>"
    if st == "degraded" and not sec.get("topics"):
        return f"<li><b>⚡ Allora 15m Vol ({hours_lbl}):</b> ошибка запроса сети</li>"
    total = int(sec.get("confirmed_unique_nonces") or 0)
    failed = int(sec.get("failed_txs") or 0)
    topic_rows = [row for row in (sec.get("topics") or []) if isinstance(row, dict)]
    sec_truncated = bool(sec.get("truncated")) or any(bool(row.get("truncated")) for row in topic_rows)
    parts: list[str] = []
    for row in topic_rows:
        asset = html.escape(str(row.get("asset") or ""))
        cnt = int(row.get("confirmed_unique_nonces") or 0)
        prefix = "≥" if row.get("truncated") else ""
        parts.append(f"{asset} {prefix}{cnt}")
    breakdown = f" ({', '.join(parts)})" if parts else ""
    total_prefix = "≥" if sec_truncated else ""
    suffix_parts: list[str] = []
    if sec_truncated:
        suffix_parts.append("неполная выборка")
    if st == "degraded":
        suffix_parts.append("деградация API")
    suffix = f" · {' · '.join(suffix_parts)}" if suffix_parts else ""
    return (
        f"<li><b>⚡ Allora 15m Vol ({hours_lbl}):</b> {total_prefix}{total} подтв. нонсов{breakdown}, "
        f"ошибок tx: {failed}{suffix}</li>"
    )


def _format_crowdcent_section(sec: dict[str, Any]) -> str:
    st = str(sec.get("status") or "unconfigured")
    if st == "unconfigured":
        return "<li><b>🏆 CrowdCent:</b> ключ не настроен</li>"
    if st == "local_only":
        rel = html.escape(str(sec.get("latest_release_date") or "—"))
        return f"<li><b>🏆 CrowdCent:</b> локальные метаданные (релиз <code>{rel}</code>)</li>"
    if st == "degraded":
        return "<li><b>🏆 CrowdCent:</b> ошибка запроса API</li>"
    rel = html.escape(str(sec.get("latest_release_date") or "—"))
    pending = int(sec.get("pending_count") or 0)
    scored = int(sec.get("scored_count") or 0)
    best = sec.get("best_scored") if isinstance(sec.get("best_scored"), dict) else None
    best_txt = ""
    if best is not None:
        cp = best.get("composite_percentile")
        up = best.get("unique_composite_percentile")
        sp = best.get("spearman_10d")
        cp_s = f"{float(cp):.1f}%" if cp is not None else "—"
        up_s = f"{float(up):.1f}%" if up is not None else "—"
        sp_s = _fmt_opt_score(sp, digits=3)
        slot = best.get("slot")
        slot_s = f"s{int(slot)}" if slot is not None else "slot"
        best_txt = f" · лучший ({slot_s}): pct {cp_s} / uniq {up_s} / ρ {sp_s}"
    return (
        f"<li><b>🏆 CrowdCent:</b> релиз <code>{rel}</code> · "
        f"pending {pending} / scored {scored}{best_txt}</li>"
    )


def _format_numerai_group(label: str, rows: list[Any]) -> str:
    if not rows:
        return ""
    bits: list[str] = []
    for r in rows[:6]:
        if not isinstance(r, dict):
            continue
        name = html.escape(str(r.get("name") or ""))
        if r.get("status") != "ok":
            bits.append(f"<code>{name}</code> (ошибка)")
            continue
        rnd = r.get("latest_round")
        rnd_s = f"R{int(rnd)}" if rnd is not None else "R—"
        stake = float(r.get("staked_nmr") or 0.0)
        sr = r.get("latest_scored_round")
        if sr is not None:
            corr_s = _fmt_opt_score(r.get("corr"))
            mmc_s = _fmt_opt_score(r.get("mmc"))
            bits.append(f"<code>{name}</code> {rnd_s}/{stake:.2f} NMR (R{int(sr)}: corr {corr_s}, mmc {mmc_s})")
        else:
            bits.append(f"<code>{name}</code> {rnd_s}/{stake:.2f} NMR (ожидает скор)")
    return f"{label}: " + "; ".join(bits)


def _format_numerai_section(sec: dict[str, Any]) -> str:
    st = str(sec.get("status") or "unconfigured")
    if st == "unconfigured":
        return "<li><b>🧠 Numerai:</b> модели не заданы (<code>HL_DIGEST_NUMERAI_*_MODELS</code>)</li>"
    total_staked = float(sec.get("total_staked_nmr") or 0.0)
    classic_raw = sec.get("classic")
    classic: list[Any] = classic_raw if isinstance(classic_raw, list) else []
    crypto_raw = sec.get("crypto")
    crypto: list[Any] = crypto_raw if isinstance(crypto_raw, list) else []
    lines = [
        x
        for x in (
            _format_numerai_group("Classic", classic),
            _format_numerai_group("Crypto", crypto),
        )
        if x
    ]
    detail = " · ".join(lines)
    return f"<li><b>🧠 Numerai ({total_staked:.2f} NMR в слотах):</b> {detail}</li>"


def _format_finzdata_section(sec: dict[str, Any]) -> str:
    if not sec or sec.get("status") == "unavailable":
        return ""
    parts: list[str] = []
    quad = sec.get("macro_quadrant")
    if quad:
        parts.append(f"<code>{html.escape(str(quad))}</code>")
    prob = sec.get("market_stress_prob")
    if prob is not None:
        parts.append(f"стресс {float(prob) * 100:.1f}%")
    ro = sec.get("risk_off_count")
    if ro is not None:
        parts.append(f"risk-off {int(ro)}/7")
    if sec.get("macro_filter_triggered") and sec.get("macro_filter_scale") is not None:
        parts.append(f"фильтр {float(sec['macro_filter_scale']):.2f}×")
    gex = sec.get("spx_net_gex_bn")
    if gex is not None:
        parts.append(f"SPX GEX {float(gex):+.1f}B")
    skew = sec.get("skew")
    if skew is not None:
        parts.append(f"SKEW {float(skew):.1f}")
    high_si = sec.get("high_si_tickers")
    if isinstance(high_si, list) and high_si:
        parts.append("SI: " + ", ".join(html.escape(str(x)) for x in high_si[:5]))
    ver_n = int(sec.get("verified_count") or 0)
    pub_n = int(sec.get("published_count") or 0)
    if ver_n or pub_n:
        parts.append(f"Verified {ver_n} / Hub {pub_n}")
    return f"<li><b>📡 FinzData:</b> {' · '.join(parts) if parts else html.escape(str(sec.get('status')))}</li>"


def format_daily_digest_html(snapshot: dict[str, Any]) -> str:
    """Format the sanitized 4-system snapshot as concise Russian Telegram Rich HTML."""
    gen_at = html.escape(str(snapshot.get("generated_at_utc") or ""))
    nmr_raw = snapshot.get("nmr_hedge")
    nmr: dict[str, Any] = nmr_raw if isinstance(nmr_raw, dict) else {}
    allora_raw = snapshot.get("allora")
    allora: dict[str, Any] = allora_raw if isinstance(allora_raw, dict) else {}
    cc_raw = snapshot.get("crowdcent")
    cc: dict[str, Any] = cc_raw if isinstance(cc_raw, dict) else {}
    num_raw = snapshot.get("numerai")
    num: dict[str, Any] = num_raw if isinstance(num_raw, dict) else {}
    fz_raw = snapshot.get("finzdata")
    fz: dict[str, Any] = fz_raw if isinstance(fz_raw, dict) else {}
    items = (
        _format_nmr_section(nmr),
        _format_allora_section(allora),
        _format_crowdcent_section(cc),
        _format_numerai_section(num),
        _format_finzdata_section(fz),
    )
    return (
        "<h1>📊 Ежедневный дайджест · 4 контура</h1>"
        f"<ul>{''.join(items)}</ul>"
        f"<footer>{gen_at} · read-only сводка hl-worker (без реальных ордеров)</footer>"
    )
