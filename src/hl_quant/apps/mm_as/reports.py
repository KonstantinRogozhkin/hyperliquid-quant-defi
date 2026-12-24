"""Session reports (Markdown, Telegram) and quote latency benchmarks."""

from __future__ import annotations

from datetime import datetime, timezone
import html
import time

import numpy as np
import pandas as pd

from hl_quant.alpha.mm.quoting import ASParams, L2BookSnapshot, compute_as_quotes
from hl_quant.alpha.mm.toxicity import EWMAVolatilityEstimator
from hl_quant.apps.mm_as.books import parse_bbo_snapshot
from hl_quant.apps.mm_as.lead_lag import LeadLagEstimator
from hl_quant.apps.mm_as.models import MMSessionSummary
from hl_quant.hl_lob_tkan import OnlineTKANEngine, TemporalKANSplineForecaster
from hl_quant.hl_testnet_executor import AssetSpec, TESTNET_API_URL


def benchmark_tick_to_quote_latency(iterations: int = 5_000) -> dict[str, float]:
    """Measure pure hot-path ``parse_bbo -> EWMA -> LeadLag -> compute_as_quotes`` latency (microseconds)."""
    spec = AssetSpec("ETH", sz_decimals=4, max_leverage=25)
    params = ASParams()
    vol = EWMAVolatilityEstimator()
    lead = LeadLagEstimator()
    latencies_ns: list[int] = []
    t0 = 1_700_000_000_000
    for i in range(max(100, iterations)):
        ts = t0 + i * 200
        bid = 2500.0 + (i % 5) * 0.1
        payload = {"coin": "ETH", "time": ts, "bbo": [{"px": str(bid), "sz": "10.0"}, {"px": str(bid + 0.2), "sz": "9.5"}]}
        lead.update_cex(ts, bid + 0.15)
        start = time.perf_counter_ns()
        bk = parse_bbo_snapshot("ETH", payload, prev_imbalance5=0.1, now_ms=ts)
        assert bk is not None
        sig = vol.update(bk.observed_ms, bk.mid_px)
        imp = lead.impulse_bps(ts, bk.mid_px)
        _ = compute_as_quotes(bk, spec, inventory_sz=0.01, sigma_tau_bps=sig, params=params, lead_impulse_bps=imp)
        latencies_ns.append(time.perf_counter_ns() - start)
    arr_us = np.array(latencies_ns, dtype=np.float64) / 1_000.0
    tot_sec = float(np.sum(latencies_ns)) / 1e9
    return {
        "iterations": float(len(latencies_ns)),
        "p50_us": round(float(np.percentile(arr_us, 50)), 2),
        "p95_us": round(float(np.percentile(arr_us, 95)), 2),
        "p99_us": round(float(np.percentile(arr_us, 99)), 2),
        "mean_us": round(float(np.mean(arr_us)), 2),
        "throughput_ticks_per_sec": round(len(latencies_ns) / max(tot_sec, 1e-9), 0),
    }


def benchmark_tkan_tick_to_quote_latency(iterations: int = 5_000) -> dict[str, float]:
    """Measure combined hot-path ``OnlineTKANEngine.on_tick -> compute_as_quotes`` latency (microseconds)."""
    rng = np.random.default_rng(7)
    n_fit = 250
    df_fit = pd.DataFrame(
        {
            "imbalance1": rng.uniform(-1.0, 1.0, size=n_fit),
            "imbalance5": rng.uniform(-1.0, 1.0, size=n_fit),
            "micro_disp_bps": rng.normal(0.0, 1.5, size=n_fit),
            "spread_bps": rng.uniform(2.0, 10.0, size=n_fit),
        }
    )
    y_fit = 3.0 * df_fit["imbalance1"].to_numpy() + 1.5 * np.tanh(df_fit["imbalance5"].to_numpy())
    fc = TemporalKANSplineForecaster(n_knots=7, lags=(0, 1, 4))
    X_fit, names = fc.build_lagged_matrix(df_fit)
    fc.fit(X_fit, y_fit, feature_names=names)

    eng = OnlineTKANEngine(fc)
    spec = AssetSpec("PENDLE", sz_decimals=0, max_leverage=10, growth_mode=False)
    params = ASParams()
    t0 = 1_700_000_000_000
    warm_bk = L2BookSnapshot("PENDLE", t0, 5.0, 5.005, 100.0, 95.0, 0.1, 5.0025, 5.0024, 9.995)
    for i in range(60):
        eng.on_tick(warm_bk, ts_ms=t0 + i * 200, mid_px=5.0025)

    latencies_ns: list[int] = []
    for i in range(max(100, iterations)):
        ts = t0 + (60 + i) * 200
        mid = 5.0025 + (i % 5) * 0.0005
        bk = L2BookSnapshot("PENDLE", ts, mid - 0.0025, mid + 0.0025, 100.0, 95.0, 0.1, mid, mid - 0.0001, 9.995)
        start = time.perf_counter_ns()
        tilt, d_snap = eng.on_tick(bk, ts_ms=ts, mid_px=mid)
        _ = compute_as_quotes(
            bk,
            spec,
            inventory_sz=0.0,
            sigma_tau_bps=8.0,
            params=params,
            tkan_tilt_bps=tilt,
            tkan_decayed=d_snap.decayed,
        )
        latencies_ns.append(time.perf_counter_ns() - start)
    arr_us = np.array(latencies_ns, dtype=np.float64) / 1_000.0
    tot_sec = float(np.sum(latencies_ns)) / 1e9
    return {
        "iterations": float(len(latencies_ns)),
        "p50_us": round(float(np.percentile(arr_us, 50)), 2),
        "p95_us": round(float(np.percentile(arr_us, 95)), 2),
        "p99_us": round(float(np.percentile(arr_us, 99)), 2),
        "mean_us": round(float(np.mean(arr_us)), 2),
        "throughput_ticks_per_sec": round(len(latencies_ns) / max(tot_sec, 1e-9), 0),
    }


def format_mm_report_markdown(summary: MMSessionSummary, params: ASParams) -> str:
    dur_sec = max(1.0, (summary.ended_ms - summary.started_ms) / 1000.0)
    ts = datetime.fromtimestamp(summary.ended_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    mk5 = f"{summary.vw_markout_5s_bps:+.2f} б.п." if summary.vw_markout_5s_bps is not None else "—"
    mk30 = f"{summary.vw_markout_30s_bps:+.2f} б.п." if summary.vw_markout_30s_bps is not None else "—"
    lines = [
        f"# Avellaneda–Stoikov Market Making · {summary.coin} ({ts})",
        "",
        f"- Режим: `{summary.mode}` (`{TESTNET_API_URL}`) · длительность **{dur_sec:.0f}с**, тиков: **{summary.ticks_observed}** (в т.ч. быстрых `bbo`: **{summary.bbo_ticks_observed}**)",
        f"- Параметры A–S: `gamma={params.gamma}`, `kappa={params.kappa}`, `tau={params.horizon_sec:.0f}s`, `base_order=${params.base_order_usd:.0f}`, `max_inv=${params.max_inventory_usd:.0f}`",
        f"- **Котировки (ALO):** выставлено **{summary.quotes_placed}**, модифицировано атомарно (`batchModify`): **{summary.quotes_modified}**, отменено {summary.quotes_cancelled} (в т.ч. приоритетных `cancel`: **{summary.urgent_cancels}**), deadband-save: **{summary.requotes_skipped_deadband}**, lead-lag pull: **{summary.lead_pulls}**, VPIN widen: **{summary.vpin_widen_events}**, API throttles: **{summary.rate_limit_throttles}** (`{summary.api_requests_per_usd_vol:.2f} req/$vol`), DMS: **{summary.dead_man_refreshes}**, очистка: {summary.final_cleanup_cancelled}, flatten: `{summary.flattened_exit_sz:g} {summary.coin}`",
        f"- **Спред и волатильность:** ср. полуспред **{summary.avg_half_spread_bps:.2f} б.п.**, ср. EWMA σ_τ **{summary.avg_sigma_tau_bps:.2f} б.п.**",
        f"- **Сделки и инвентарь:** {summary.fills_count} ({summary.buy_fills}B / {summary.sell_fills}S), оборот **${summary.volume_usd:,.2f}**, Maker доля **{summary.maker_share_pct:.1f}%**, дельта-инвентарь `{summary.end_inventory_sz:g} {summary.coin}` (пик `${summary.max_abs_inventory_usd:,.1f}`)",
        f"- **PnL и Markout:** итог **{summary.net_pnl_usd:+,.4f}$** (спред {summary.realized_spread_pnl_usd:+,.4f}$ + MTM {summary.inventory_mtm_pnl_usd:+,.4f}$ + комиссия {summary.fees_usd:+,.4f}$) · Markout +5s **{mk5}** / +30s **{mk30}**",
    ]
    if summary.halt_events:
        lines.append(f"- **Защитные паузы:** {', '.join(summary.halt_events[:5])}")
    if summary.dms_left_armed:
        lines.append("- ⚠️ **Внимание (DMS):** не все ордера подтверждены отменёнными — Dead Man's Switch (`scheduleCancel`) оставлен активным!")
    return "\n".join(lines) + "\n"


def format_mm_telegram_rich_html(summary: MMSessionSummary, params: ASParams) -> str:
    """Plain-Russian Telegram Rich HTML table (``sendRichMessage``) for MM session summary."""
    dt = datetime.fromtimestamp(summary.ended_ms / 1000, tz=timezone.utc)
    date_str = dt.strftime("%d.%m.%Y")
    time_str = dt.strftime("%H:%M UTC")
    dur_sec = max(1.0, (summary.ended_ms - summary.started_ms) / 1000.0)
    dot = "🟢" if summary.net_pnl_usd >= 0 else "🔴"
    mk5 = f"{summary.vw_markout_5s_bps:+.1f} б.п." if summary.vw_markout_5s_bps is not None else "—"
    rows = [
        '<tr><th align="left">Показатель</th><th align="right">Значение</th></tr>',
        f'<tr><td align="left">Монета / режим</td><td align="right"><b>{html.escape(summary.coin)}</b> ({html.escape(summary.mode)})</td></tr>',
        f'<tr><td align="left">Длительность / тиков L2</td><td align="right">{dur_sec:.0f}с · {summary.ticks_observed} тиков</td></tr>',
        f'<tr><td align="left">Ср. полуспред / σ_τ</td><td align="right">{summary.avg_half_spread_bps:.2f} б.п. / {summary.avg_sigma_tau_bps:.1f} б.п.</td></tr>',
        f'<tr><td align="left">Ордера ALO (выст. / отм. / deadband)</td><td align="right">{summary.quotes_placed} / {summary.quotes_cancelled} / {summary.requotes_skipped_deadband}</td></tr>',
        f'<tr><td align="left">Сделки / оборот / Maker</td><td align="right">{summary.fills_count} ({summary.buy_fills}B/{summary.sell_fills}S) · ${summary.volume_usd:,.1f} · {summary.maker_share_pct:.0f}%</td></tr>',
        f'<tr><td align="left">Инвентарь (конец / пик)</td><td align="right">{summary.end_inventory_sz:g} {html.escape(summary.coin)} / ${summary.max_abs_inventory_usd:,.1f}</td></tr>',
        f'<tr><td align="left">Итог PnL / Markout +5s</td><td align="right">{dot} {summary.net_pnl_usd:+,.4f}$ · {html.escape(mk5)}</td></tr>',
    ]
    dms_warn = (
        "<p>⚠️ <b>Внимание:</b> не все ордера подтверждены отменёнными — Dead Man's Switch "
        "(<code>scheduleCancel</code>) оставлен активным для авто-снятия!</p>"
        if summary.dms_left_armed
        else ""
    )
    footer_note = (
        "DMS оставлен активным для авто-очистки"
        if summary.dms_left_armed
        else "финальная очистка ордеров выполнена"
    )
    return (
        f"<h1>📐 Маркет-мейкер A–S · {html.escape(summary.coin)} · {html.escape(date_str)}</h1>"
        f"<p><b>Параметры ({html.escape(time_str)}):</b> γ={params.gamma}, κ={params.kappa}, "
        f"ордер ${params.base_order_usd:.0f}, лимит инвентаря ${params.max_inventory_usd:.0f}</p>"
        f"{dms_warn}"
        f'<table bordered striped>{"".join(rows)}</table>'
        f"<footer>Hyperliquid Testnet · Avellaneda–Stoikov ALO ({footer_note})</footer>"
    )
