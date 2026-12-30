"""Record public Hyperliquid L2 + trades, calibrate Avellaneda-Stoikov (kappa, A, sigma) and sweep (gamma, kappa).

``run_mm_calibration`` is the former body of ``main()`` in ``scripts/analytics/run_hl_mm_calibration.py`` (moved
verbatim). Read-only public market data; zero orders sent.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import time
from typing import Any

from hl_quant.common.http import make_client
import pandas as pd
import typer
from hl_quant import hl_microstructure as ms
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant.apps.mm_calibration.capture import (
    load_fresh_bus_books,
    prefilter_candidates_by_live_bbo,
    record_from_bus_snapshots,
    resolve_calibration_coins,
)
from hl_quant.apps.mm_calibration.fitting import (
    _atomic_write_text,
    _backfill_legacy_calibration_toxicity,
    _effective_cal_min_book_spread_bps,
    _fit_coin_tkan_model,
    _infer_sz_decimals,
)
from hl_quant.execution.contracts import AssetSpec


def run_mm_calibration(
    *,
    coins: str,
    duration_sec: float,
    ws_network: str,
    horizon_sec: float,
    window_sec: float,
    adverse_horizon_sec: float | None,
    capture_dir: Path,
    reuse_existing: bool,
    report_path: Path | None,
    hip3_growth_mode: bool,
    sync_paper_universe: bool,
    min_book_spread_bps: float,
    min_bbo_bps: float,
    reuse_bus_snapshots: bool,
) -> None:
    coin_list = resolve_calibration_coins(
        coins,
        capture_dir=capture_dir,
        hip3_growth_mode=hip3_growth_mode,
        sync_paper_universe=sync_paper_universe,
        min_book_spread_bps=min_book_spread_bps,
    )
    if not coin_list:
        raise typer.BadParameter("coins must be non-empty")

    l2_path = capture_dir / "l2_ticks.parquet"
    trades_path = capture_dir / "trades.parquet"
    if not (reuse_existing and l2_path.is_file()):
        bus_books = load_fresh_bus_books(capture_dir.parent) if reuse_bus_snapshots else {}
        if min_bbo_bps > 0.0:
            missing_bus = [c for c in coin_list if c not in bus_books]
            if missing_bus:
                try:
                    with make_client(timeout=6.0, retries=2) as bbo_client:
                        coin_list, skipped_bbo = prefilter_candidates_by_live_bbo(
                            coin_list,
                            min_bbo_bps=min_bbo_bps,
                            bus_books=bus_books,
                            client=bbo_client,
                        )
                except Exception:
                    coin_list, skipped_bbo = prefilter_candidates_by_live_bbo(
                        coin_list,
                        min_bbo_bps=min_bbo_bps,
                        bus_books=bus_books,
                        client=None,
                    )
            else:
                coin_list, skipped_bbo = prefilter_candidates_by_live_bbo(
                    coin_list,
                    min_bbo_bps=min_bbo_bps,
                    bus_books=bus_books,
                    client=None,
                )
            if skipped_bbo:
                typer.echo(
                    f"Pre-filtered {len(skipped_bbo)} compressed coins (< {min_bbo_bps:.2f} bps BBO): "
                    f"{json.dumps(skipped_bbo)}",
                    err=True,
                )
        if coin_list:
            meta: dict[str, Any] | None = None
            if reuse_bus_snapshots and ws_network.lower() == "mainnet" and all(c in bus_books for c in coin_list):
                typer.echo(
                    f"Reusing fresh hl_market_data_bus snapshots for {duration_sec:.0f}s calibration on {coin_list}...",
                    err=True,
                )
                meta = record_from_bus_snapshots(
                    coin_list,
                    data_root=capture_dir.parent,
                    duration_sec=duration_sec,
                    output_dir=capture_dir,
                )
            if meta is None:
                ws_url = ms.MAINNET_WS_URL if ws_network.lower() == "mainnet" else ms.TESTNET_WS_URL
                typer.echo(
                    f"Recording {duration_sec:.0f}s of public HL {ws_network} WS L2 + trades for {coin_list}...",
                    err=True,
                )
                meta = asyncio.run(
                    ms.record_hl_microstructure(
                        coin_list,
                        duration_sec=duration_sec,
                        output_dir=capture_dir,
                        ws_url=ws_url,
                    )
                )
            typer.echo(f"Captured: {json.dumps(meta)}", err=True)

    l2_all = pd.read_parquet(l2_path) if (coin_list and l2_path.is_file()) else pd.DataFrame()
    trades_all = pd.read_parquet(trades_path) if (coin_list and trades_path.is_file()) else pd.DataFrame()

    queue_summary_path = capture_dir.parent / "hl_mm_paper_queue" / "summary.json"
    online_summaries: dict[str, dict] = {}
    if queue_summary_path.is_file():
        try:
            loaded_qs = json.loads(queue_summary_path.read_text(encoding="utf-8"))
            if isinstance(loaded_qs, dict) and isinstance(loaded_qs.get("summaries"), dict):
                online_summaries = loaded_qs["summaries"]
        except Exception:
            online_summaries = {}

    prior_calibrations: dict[str, dict] = {}
    prior_cal_path = capture_dir / "calibration.json"
    if prior_cal_path.is_file():
        try:
            loaded_prior_cal = json.loads(prior_cal_path.read_text(encoding="utf-8"))
            if isinstance(loaded_prior_cal, dict):
                prior_calibrations = {
                    str(k): v for k, v in loaded_prior_cal.items() if isinstance(v, dict)
                }
        except Exception:
            prior_calibrations = {}
    prior_tkan_models: dict[str, dict] = {}
    prior_tkan_path = capture_dir / "tkan_models.json"
    if prior_tkan_path.is_file():
        try:
            loaded_prior_tkan = json.loads(prior_tkan_path.read_text(encoding="utf-8"))
            if isinstance(loaded_prior_tkan, dict):
                prior_tkan_models = {
                    str(k): v for k, v in loaded_prior_tkan.items() if isinstance(v, dict)
                }
        except Exception:
            prior_tkan_models = {}

    calibrations: dict[str, dict] = {}
    tkan_models: dict[str, dict] = {}
    md_lines = [
        "# Калибровка Avellaneda–Stoikov (γ, κ) на реальных тиках Hyperliquid WebSocket",
        "",
        f"- Источник тиков: публичный read-only WebSocket `{ws_network}` · окно оценки λ(δ): `{window_sec:.0f}с`, горизонт τ: `{horizon_sec:.0f}с`",
        "",
        "## Эмпирическая калибровка интенсивности прихода ордеров λ(δ) = A · exp(-κ · δ)",
        "",
        "| Монета | Тиков L2 | Сделок | Мед. спред | σ_1s | σ_τ | κ (1/б.п.) | A (1/с) | R² | Мин. полуспред 1/κ+fee (б.п.) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    hip3_fee_by_coin: dict[str, float] = {}
    if not reuse_existing and hip3_growth_mode and any(":" in c for c in coin_list):
        try:
            from hl_quant.hl_hip3_builder_arb import fetch_hip3_builders_and_markets

            with make_client(timeout=8.0, retries=2) as fee_client:
                _, h3_mkts = fetch_hip3_builders_and_markets(fee_client, min_day_vol_usd=0.0)
            for hm in h3_mkts:
                if getattr(hm, "full_symbol", ""):
                    hip3_fee_by_coin[str(hm.full_symbol)] = float(getattr(hm, "est_maker_fee_bps", mm.HIP3_GROWTH_MAKER_FEE_BPS))
        except Exception:
            hip3_fee_by_coin = {}

    sweep_blocks: list[str] = []
    for coin in coin_list:
        l2_c = l2_all[l2_all["coin"] == coin].copy() if "coin" in l2_all.columns else l2_all.copy()
        if "source" in l2_c.columns and (l2_c["source"] == "bbo").any() and (l2_c["source"] == "l2Book").any():
            dedup_col = "book_time_ms" if "book_time_ms" in l2_c.columns else "recv_ms"
            l2_c = l2_c.sort_values([dedup_col, "source"]).drop_duplicates(subset=[dedup_col], keep="last")
        tr_c = trades_all[trades_all["coin"] == coin].copy() if (not trades_all.empty and "coin" in trades_all.columns) else pd.DataFrame()
        if not l2_c.empty and not tr_c.empty:
            if "book_time_ms" in l2_c.columns and "trade_time_ms" in tr_c.columns:
                tr_c = tr_c[tr_c["trade_time_ms"] >= int(l2_c["book_time_ms"].min()) - 1_000].copy()
            if "recv_ms" in l2_c.columns and "recv_ms" in tr_c.columns:
                tr_c = tr_c[tr_c["recv_ms"] >= int(l2_c["recv_ms"].min())].copy()
        if l2_c.empty:
            continue
        coin_hip3_growth = bool(hip3_growth_mode and mm.is_hip3_growth_market(coin))
        coin_maker_fee_bps = (
            hip3_fee_by_coin[coin]
            if coin in hip3_fee_by_coin
            else (mm.HIP3_GROWTH_MAKER_FEE_BPS if coin_hip3_growth else 1.5)
        )
        eff_adv_horizon = float(adverse_horizon_sec) if adverse_horizon_sec is not None else float(horizon_sec)
        cal_min_book_sp = _effective_cal_min_book_spread_bps(
            min_book_spread_bps,
            is_growth=coin_hip3_growth,
        )
        cal = mm.calibrate_as_arrival_intensity(
            l2_c,
            tr_c,
            coin=coin,
            horizon_sec=horizon_sec,
            window_sec=window_sec,
            adverse_horizon_sec=eff_adv_horizon,
            maker_fee_bps=coin_maker_fee_bps,
            is_growth_mode=coin_hip3_growth,
            min_book_spread_bps=cal_min_book_sp,
        )
        cal_dict = cal.to_dict()
        online_c = online_summaries[coin] if isinstance(online_summaries.get(coin), dict) else None
        if online_c:
            if online_c.get("ewma_kappa") is not None:
                cal_dict["online_ewma_kappa"] = float(online_c["ewma_kappa"])
            if online_c.get("ewma_markout_bps") is not None:
                cal_dict["online_ewma_markout_bps"] = float(online_c["ewma_markout_bps"])
        calibrations[coin] = cal_dict
        try:
            tkan_doc = _fit_coin_tkan_model(l2_c, coin=coin)
            if tkan_doc is not None:
                tkan_models[coin] = tkan_doc
        except Exception:
            pass
        md_lines.append(
            f"| **{coin}** | {cal.l2_ticks} | {cal.trades_count} | {cal.median_book_spread_bps:.2f} б.п. | "
            f"{cal.empirical_sigma_1s_bps:.2f} б.п. | {cal.empirical_sigma_tau_bps:.1f} б.п. | "
            f"**{cal.kappa_per_bp:.3f}** | {cal.arrival_a_per_sec:.3f} | {cal.r2_fit:.2f} | {cal.implied_min_half_spread_bps:.2f} |"
        )

        med_mid = float((pd.to_numeric(l2_c["best_bid"], errors="coerce") + pd.to_numeric(l2_c["best_ask"], errors="coerce")).median() * 0.5)
        spec = AssetSpec(coin=coin, sz_decimals=_infer_sz_decimals(coin, med_mid), max_leverage=25)
        k_grid = tuple(sorted({round(cal.kappa_per_bp, 3), round(cal.kappa_per_bp * 0.5, 3), round(cal.kappa_per_bp * 1.5, 3), 0.35}))
        base_p = mm.ASParams(
            horizon_sec=horizon_sec,
            default_sigma_bps=max(4.0, cal.empirical_sigma_tau_bps),
            base_order_usd=40.0,
            max_inventory_usd=120.0,
            maker_fee_bps=coin_maker_fee_bps,
            hip3_growth_mode=coin_hip3_growth,
            min_half_spread_bps=2.0,
            requote_threshold_bps=1.0,
        )
        sw = mm.sweep_as_parameters_on_l2(l2_c, spec, trades_df=tr_c, gammas=(0.01, 0.03, 0.08, 0.15), kappas=k_grid, base_params=base_p)
        capture_dir.mkdir(parents=True, exist_ok=True)
        sw_tmp = capture_dir / f".sweep_{coin}.tmp.{os.getpid()}.parquet"
        sw.to_parquet(sw_tmp, index=False)
        sw_tmp.replace(capture_dir / f"sweep_{coin}.parquet")

        sweep_blocks += [
            "",
            f"## Реплей-сетка (γ, κ) на реальных тиках · {coin} (топ-8 по Net PnL)",
            "",
            "| γ | κ | Сделок (B/S) | Оборот ($) | Полуспред | Пик инв. ($) | Spread PnL | MTM | Комиссия | Net PnL | Markout +5s |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in sw.head(8).itertuples(index=False):
            mk5 = f"{r.markout_5s_bps:+.2f} б.п." if bool(pd.notna(r.markout_5s_bps)) else "—"
            sweep_blocks.append(
                f"| {r.gamma:.2f} | {r.kappa:.3f} | {r.fills} ({r.buy_fills}/{r.sell_fills}) | ${r.volume_usd:,.0f} | "
                f"{r.avg_half_spread_bps:.2f} б.п. | ${r.max_abs_inv_usd:,.0f} | {r.spread_pnl_usd:+.4f}$ | "
                f"{r.mtm_pnl_usd:+.4f}$ | {r.fees_usd:+.4f}$ | **{r.net_pnl_usd:+.4f}$** | {mk5} |"
            )

    now_ms = int(time.time() * 1000)
    preserve_max_age_ms = 48 * 3_600_000
    for coin, prev_row in prior_calibrations.items():
        if coin not in calibrations:
            prev_obs_ms = int(prev_row.get("observed_at_ms") or 0)
            prev_ticks = int(prev_row.get("l2_ticks") or 0)
            if prev_ticks > 0 and prev_obs_ms > 0 and (now_ms - prev_obs_ms) <= preserve_max_age_ms:
                calibrations[coin] = _backfill_legacy_calibration_toxicity(
                    coin,
                    prev_row,
                    hip3_growth_mode=hip3_growth_mode,
                    min_book_spread_bps=min_book_spread_bps,
                )
                if coin not in tkan_models and coin in prior_tkan_models:
                    tkan_models[coin] = prior_tkan_models[coin]

    if not calibrations and prior_calibrations:
        calibrations = {
            coin: _backfill_legacy_calibration_toxicity(
                coin,
                prev_row,
                hip3_growth_mode=hip3_growth_mode,
                min_book_spread_bps=min_book_spread_bps,
            )
            for coin, prev_row in prior_calibrations.items()
        }

    md = "\n".join(md_lines + sweep_blocks) + "\n"
    capture_dir.mkdir(parents=True, exist_ok=True)
    if calibrations or not prior_cal_path.is_file():
        _atomic_write_text(capture_dir / "calibration.json", json.dumps(calibrations, indent=2))
    if tkan_models:
        _atomic_write_text(capture_dir / "tkan_models.json", json.dumps(tkan_models, indent=2))
    _atomic_write_text(capture_dir / "calibration_report.md", md)
    if report_path is not None:
        _atomic_write_text(report_path, md)
    typer.echo(md)
