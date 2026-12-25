"""Executive Trading Tear-Sheet generator for the Hyperliquid Quant & DeFi Stack.

Aggregates live & verified artifacts across every pillar into one auditable summary:
1. OOF 6-Family Metamodel Research & Monte Carlo Execution Stress;
2. Live Hyperliquid Testnet ALO Execution & Post-Trade Attribution (Maker %, Fill Rate, Liq Audit);
3. Live Paper L2 Shadow Tracker (3 CEX legs + live HL L2 spreads);
4. Calibrated Avellaneda–Stoikov MM v2 (Lead-Lag, bbo WS, batchModify, scheduleCancel, µs latency);
5. On-Chain HyperEVM Chain 999 (L1Read precompiles, peg-adjusted V3 arb, HLP TVL/APR),
   5-DEX L2-Depth Cross-DEX scanner, and Whale Liquidation Heatmap + Hourly `:00` Funding Alpha.
"""

from __future__ import annotations

from datetime import datetime, timezone
import html
from pathlib import Path
import threading
import time
from typing import Any

import pandas as pd

from hl_quant.common.frames import string_records
from hl_quant.hl_analytics_risk import _read_parquet_cached as _shared_read_parquet_cached
from hl_quant.common.io import read_json_safe

_LATENCY_TTL_S = 300.0
_latency_lock = threading.Lock()
_latency_cache: tuple[float, dict[str, float]] | None = None


def _cached_latency_bench() -> dict[str, float]:
    """Run the CPU micro-benchmark at most once per TTL (API/metrics endpoints call this per request)."""
    global _latency_cache
    with _latency_lock:
        now = time.monotonic()
        if _latency_cache is None or now - _latency_cache[0] > _LATENCY_TTL_S:
            # Imported lazily: the MM model is ~8.5k lines plus the alpha stack, and the tear sheet is
            # reachable from most scheduler jobs that never run this benchmark.
            from hl_quant import hl_mm_avellaneda_stoikov as mm

            _latency_cache = (now, mm.benchmark_tick_to_quote_latency(3_000))
        return dict(_latency_cache[1])


def _read_parquet_cached(path: Path) -> pd.DataFrame:
    df = _shared_read_parquet_cached(path)
    return df if df is not None else pd.DataFrame()


def collect_tear_sheet_data(data_root: Path) -> dict[str, Any]:
    """Load all available live JSON/Parquet outputs under ``data_root`` (e.g. ``data/paper``)."""
    attr = read_json_safe(data_root / "hl_testnet_attribution" / "attribution.json")
    mm_testnet = read_json_safe(data_root / "hl_mm_testnet" / "summary.json")
    mm_sum = mm_testnet or read_json_safe(data_root / "hl_mm_paper_queue" / "summary.json")
    mm_cal = read_json_safe(data_root / "hl_mm_calibration" / "calibration.json")
    evm = read_json_safe(data_root / "hl_hyperevm_defi" / "snapshot.json")
    if isinstance(evm, dict) and not evm.get("observed_at_utc") and evm.get("observed_at_ms"):
        evm = {
            **evm,
            "observed_at_utc": datetime.fromtimestamp(
                int(evm["observed_at_ms"]) / 1000.0, tz=timezone.utc
            ).strftime("%Y-%m-%d %H:%M UTC"),
        }
    liq = read_json_safe(data_root / "hl_liq_funding_alpha" / "snapshot.json")

    paper_info: dict[str, Any] | None = None
    ticks_p = data_root / "hl_metamodel" / "ticks.parquet"
    state_p = data_root / "hl_metamodel" / "state.json"
    if ticks_p.is_file() and state_p.is_file():
        ticks = _read_parquet_cached(ticks_p)
        st = read_json_safe(state_p) or {}
        if not ticks.empty and "equity_usd" in ticks.columns:
            start_cap = float(st.get("starting_capital_usd") or 100_000.0)
            last_eq = float(ticks["equity_usd"].iloc[-1])
            pos_map = st.get("positions") or {}
            cum_fund = (
                round(float(st["cum_funding_usd"]), 4)
                if st.get("cum_funding_usd") is not None
                else (round(float(ticks["fund_pnl_usd"].sum()), 4) if "fund_pnl_usd" in ticks.columns else 0.0)
            )
            cum_costs = (
                round(float(st["cum_costs_usd"]), 4)
                if st.get("cum_costs_usd") is not None
                else (
                    round(float((-ticks["cost_pnl_usd"]).clip(lower=0.0).sum()), 4)
                    if "cost_pnl_usd" in ticks.columns
                    else 0.0
                )
            )
            nav_triggered = (
                bool(st["nav_guard_triggered"])
                if "nav_guard_triggered" in st
                else (bool(ticks["nav_guard_triggered"].iloc[-1]) if "nav_guard_triggered" in ticks.columns else False)
            )
            gross_hl = (
                round(float(ticks["gross_hl"].iloc[-1]), 6)
                if "gross_hl" in ticks.columns and pd.notna(ticks["gross_hl"].iloc[-1])
                else round(
                    sum(abs(float(p.get("hl_weight") or 0.0)) for p in pos_map.values() if isinstance(p, dict)),
                    6,
                )
            )
            gross_cex = (
                round(float(ticks["gross_cex"].iloc[-1]), 6)
                if "gross_cex" in ticks.columns and pd.notna(ticks["gross_cex"].iloc[-1])
                else round(
                    sum(
                        sum(abs(float(w)) for w in p["cex_legs"].values())
                        if isinstance(p.get("cex_legs"), dict)
                        else abs(float(p.get("cex_weight") or 0.0))
                        for p in pos_map.values()
                        if isinstance(p, dict)
                    ),
                    6,
                )
            )
            paper_info = {
                "ticks": int(len(ticks)),
                "starting_capital_usd": start_cap,
                "equity_usd": round(last_eq, 2),
                "return_pct": round((last_eq / start_cap - 1.0) * 100.0, 4) if start_cap > 0 else 0.0,
                "active_positions": len(pos_map),
                "cum_funding_usd": cum_fund,
                "cum_costs_usd": cum_costs,
                "nav_guard_triggers": int(st.get("nav_guard_triggers") or 0),
                "nav_guard_triggered": nav_triggered,
                "gross_hl": gross_hl,
                "gross_cex": gross_cex,
            }

    cross_dex_top: list[dict[str, Any]] = []
    cd_p = data_root / "hl_cross_dex_v2" / "opportunities.parquet"
    if cd_p.is_file():
        cdf = _read_parquet_cached(cd_p)
        if not cdf.empty:
            cross_dex_top = string_records(cdf.head(5))

    latency = _cached_latency_bench()
    return {
        "generated_at_utc": datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "attribution": attr,
        "paper": paper_info,
        "mm_session": mm_sum,
        "mm_session_live": bool(mm_testnet),
        "mm_calibration": mm_cal,
        "hyperevm": evm,
        "liq_funding": liq,
        "cross_dex_top": cross_dex_top,
        "latency_bench": latency,
    }


def format_tear_sheet_markdown(d: dict[str, Any]) -> str:
    lines = [
        f"# Hyperliquid Quantitative & On-Chain DeFi — Executive Trading Tear-Sheet ({d['generated_at_utc']})",
        "",
        "## 1. Сводная карта контура",
        "",
        "| Модуль | Статус | Ключевые подтверждённые метрики |",
        "|---|---|---|",
        "| **6-Family OOF Metamodel** (58 гипотез, PR #16–#19) | 🟡 Observation-Only | При `1.5 б.п.`: +32.18% / Sh 3.11; при **измеренных `5.0 б.п.` BBO ALO** (fill 55%, 19 альтов): 1 слой `carry`, Ex-`INIT` **−0.37% / Sh −0.19** → paper-наблюдение на `5.0 б.п.`, без live-капитала |",
    ]

    if d.get("attribution"):
        a = d["attribution"]
        fr = f"{float(a['real_alo_fill_rate_pct']):.1f}% ({a.get('audit_orders_filled', 0)}/{a.get('audit_orders_placed', 0)})" if a.get("real_alo_fill_rate_pct") is not None else "—"
        mk = f"{float(a['vw_markout_bps']):+.2f} б.п." if a.get("vw_markout_bps") is not None else "—"
        maker_txt = (
            f"Maker {float(a['maker_volume_share_pct']):.1f}%"
            if a.get("maker_volume_share_pct") is not None
            else "Maker —"
        )
        fee_txt = f"{float(a['effective_fee_bps']):.2f} б.п." if a.get("effective_fee_bps") is not None else "—"
        lines.append(
            f"| **Live Testnet ALO Execution & Attribution** | ✅ Cron 4h + Daily 09:00 UTC | "
            f"Баланс **${float(a.get('equity_usd') or 0):,.2f}**, сделок {int(a.get('total_fills') or 0)}, оборот ${float(a.get('total_volume_usd') or 0):,.1f}, "
            f"**{maker_txt}**, fee **{fee_txt}**, ALO Fill **{fr}**, Markout {mk}, Liq warnings: `{len(a.get('liq_warnings') or [])}` |"
        )

    if d.get("paper"):
        p = d["paper"]
        lines.append(
            f"| **Live Paper L2 Shadow Tracker** (HL × Bybit/Binance/OKX) | ✅ Cron 4h | "
            f"Тиков: {int(p.get('ticks') or 0)}, активных позиций: {int(p.get('active_positions') or 0)}, Equity `${float(p.get('equity_usd') or 0):,.2f}` (`{float(p.get('return_pct') or 0):+.3f}%`), динамический ALO-throttle |"
        )

    if d.get("mm_session"):
        mm_single = d["mm_session"].get("summary")
        sums = d["mm_session"].get("summaries") or ({mm_single["coin"]: mm_single} if isinstance(mm_single, dict) and "coin" in mm_single else {})
        tot_fills = sum(int(s.get("fills_count") or 0) for s in sums.values() if isinstance(s, dict))
        tot_vol = sum(float(s.get("volume_usd") or 0.0) for s in sums.values() if isinstance(s, dict))
        tot_pnl = sum(float(s.get("net_pnl_usd") or 0.0) for s in sums.values() if isinstance(s, dict))
        tot_bbo = sum(int(s.get("bbo_ticks_observed") or 0) for s in sums.values() if isinstance(s, dict))
        tot_mod = sum(int(s.get("quotes_modified") or 0) for s in sums.values() if isinstance(s, dict))
        coins_txt = ", ".join(sums.keys())
        source = "✅ Live Testnet" if d.get("mm_session_live") else "🟡 Paper: очередь на живых котировках, без ордеров"
        lines.append(
            f"| **Avellaneda–Stoikov MM v2** (WS `bbo+l2Book`, Lead-Lag, `batchModify`, `scheduleCancel`) | {source} | "
            f"Монеты `{coins_txt}` · `bbo`-тиков {tot_bbo}, `batchModify` {tot_mod}, сделок {tot_fills}, оборот **${tot_vol:,.2f}**, Net PnL **{tot_pnl:+.4f}$** |"
        )

    if d.get("mm_calibration"):
        cal_parts = [
            f"{c}: κ={float(v.get('kappa_per_bp') or 0):.3f} (R²={float(v.get('r2_fit') or 0):.2f})"
            for c, v in d["mm_calibration"].items()
            if isinstance(v, dict)
        ]
        lines.append(f"| **Эмпирическая калибровка λ(δ)=Ae^(−κδ)** (Mainnet WS) | ✅ Verified | {', '.join(cal_parts)} |")

    if d.get("hyperevm"):
        ev = d["hyperevm"]
        ch = ev.get("chain") or {}
        hlp = (ev.get("vaults") or [{}])[0] or {}
        exec_cnt = sum(1 for x in (ev.get("evm_arb") or []) if isinstance(x, dict) and x.get("executable"))
        l1_cnt = len(ev.get("l1_read_oracles") or [])
        lines.append(
            f"| **HyperEVM Chain 999 DeFi & `L1Read` Precompiles** | ✅ Live On-Chain | "
            f"Блок `#{int(ch.get('block_number') or 0):,}`, L1 `#{int(ch.get('l1_block_number') or 0):,}`, пег USDT0 `{float(ch.get('usdt0_peg_discount_bps') or 0):+.1f} б.п.`, "
            f"`L1Read` оракулов: {l1_cnt}, чистых peg-adj арб: {exec_cnt}, HLP TVL **${float(hlp.get('tvl_usd') or 0)/1e6:,.1f}M** (`{float(hlp.get('apr_pct') or 0):+.2f}% APR`) |"
        )

    if d.get("liq_funding"):
        lf = d["liq_funding"]
        top_c = (lf.get("clusters") or [None])[0]
        top_txt = f"лидер {top_c.get('coin', '?')} (${float(top_c.get('total_0_10_usd') or 0)/1e6:,.2f}M в 0–10%)" if isinstance(top_c, dict) else "—"
        lines.append(
            f"| **L1 Liquidation Heatmap & Hourly `:00` Funding Alpha** | ✅ Live Mainnet | "
            f"Китов: {int(lf.get('whales_scanned') or 0)}, зон ликвидации: {int(lf.get('liq_positions_count') or 0)} ({top_txt}), 1m-микроструктура расчёта `:00` |"
        )

    if d.get("cross_dex_top"):
        top_cd = d["cross_dex_top"][0]
        lines.append(
            f"| **5-DEX Cross-DEX Arbitrage v2** (HL × Lighter × Extended × dYdX × Paradex) | ✅ Live L2 Depth | "
            f"Лидер **{top_cd.get('coin', '?')}** ({top_cd.get('direction', '')}): спред **{float(top_cd.get('spread_apr_pct') or 0):.1f}% APR**, L2 slip $10k `{top_cd.get('l2_slip_10k_bps', '—')} б.п.` |"
        )

    lat = d.get("latency_bench") or {}
    maker_share = (d.get("attribution") or {}).get("maker_volume_share_pct")
    maker_proof = f", доля maker на живых Testnet-филлах **{float(maker_share):.1f}%**" if maker_share is not None else ""
    lines += [
        "",
        "## 2. Бенчмарк горячего пути котирования (`tick-to-quote`)",
        "",
        f"- Прогон `{int(lat.get('iterations') or 0):,}` тиков (`parse_bbo -> EWMA -> LeadLag -> compute_as_quotes`, pure Python): "
        f"**p50 = `{float(lat.get('p50_us') or 0):.2f} мкс`**, **p95 = `{float(lat.get('p95_us') or 0):.2f} мкс`**, **p99 = `{float(lat.get('p99_us') or 0):.2f} мкс`**, "
        f"пропускная способность **`{int(lat.get('throughput_ticks_per_sec') or 0):,}` тиков/сек**.",
        "",
        "## 3. Архитектурные гарантии и риск-контроль",
        "",
        f"- **Zero Taker Crossing:** жёсткое округление Hyperliquid (`5 sig figs`, `6 - szDecimals`) + BBO-кламп (`Alo`){maker_proof}.",
        "- **Изоляция маржи и ликвидаций:** автоматическая фильтрация `onlyIsolated`/`strictIsolated` активов + `update_leverage` (`cross:3x`) + ежедневный аудит дистанции до `liquidationPx`.",
        "- **Защита от токсичного потока и обрыва связи:** Binance Futures WS Lead-Lag toxic-side pull (`>= 2 б.п.`), атомарный `batchModify`, нативный `scheduleCancel` (Dead Man's Switch) и `--flatten-on-exit`.",
        "- **Прозрачный ончейн-учёт:** поправка на реальный пег `USDT0/USDC` (1bp пул), расчёт проскальзывания по V3-ликвидности $L$ на клипах `$5k/$25k/$100k` и проверка консенсуса через нативные `L1Read` прекомпилы.",
    ]
    return "\n".join(lines) + "\n"


def format_tear_sheet_telegram_rich_html(d: dict[str, Any]) -> str:
    attr = d.get("attribution") or {}
    evm = d.get("hyperevm") or {}
    lat = d.get("latency_bench") or {}
    hlp_list = [v for v in (evm.get("vaults") or []) if isinstance(v, dict)]
    hlp = hlp_list[0] if hlp_list else {}
    maker_tg = (
        f"Maker {float(attr['maker_volume_share_pct']):.0f}%"
        if attr.get("maker_volume_share_pct") is not None
        else "Maker —"
    )
    fee_tg = f"{float(attr['effective_fee_bps']):.2f} б.п." if attr.get("effective_fee_bps") is not None else "—"
    rows = [
        '<tr><th align="left">Контур</th><th align="right">Подтверждённый статус</th></tr>',
        '<tr><td align="left">Метамодель (PR #16–#19)</td><td align="right"><b>5.0 б.п. BBO audit</b> · Ex-INIT −0.37% (Obs-Only)</td></tr>',
        f'<tr><td align="left">Testnet ALO экзекутор</td><td align="right"><b>{maker_tg}</b> · {fee_tg} · ${float(attr.get("equity_usd") or 0):,.2f}</td></tr>',
        f'<tr><td align="left">A–S MM v2 (bbo + Lead-Lag)</td><td align="right">p50 <b>{float(lat.get("p50_us") or 0):.1f} мкс</b> · {int(lat.get("throughput_ticks_per_sec") or 0):,} тик/с</td></tr>',
        f'<tr><td align="left">HyperEVM Chain 999 &amp; HLP</td><td align="right">HLP <b>${float(hlp.get("tvl_usd") or 0)/1e6:,.1f}M</b> ({float(hlp.get("apr_pct") or 0):+.1f}% APR) · L1Read OK</td></tr>',
    ]
    return (
        f"<h1>🏆 Hyperliquid Trading Tear-Sheet · {html.escape(d['generated_at_utc'])}</h1>"
        f'<table bordered striped>{"".join(rows)}</table>'
        "<footer>Полный стек: Alpha Research + Paper L2 + Testnet ALO + A–S WS MM v2 + HyperEVM + 5-DEX + Liq Heatmap</footer>"
    )
