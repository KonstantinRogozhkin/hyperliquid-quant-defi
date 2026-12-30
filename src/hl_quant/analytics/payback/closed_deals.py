"""Closed deals of the payback report: did a round trip earn its costs back, per book and for the latest ones."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.analytics.payback.rows import _extract_positions_list
from hl_quant.common.num import lenient_float as _sf
from hl_quant.common.parquet import read_parquet_cached
from hl_quant.portfolio.payback_bridge import paid_back_count


def _clean_opt_str(val: Any) -> str:
    if val is None:
        return ""
    try:
        missing = bool(pd.isna(val))
    except (TypeError, ValueError):  # array-like values: ambiguous truth value, not a scalar NA
        missing = False
    s = "" if missing else str(val).strip()
    return "" if s.lower() == "nan" else s


def _fmt_ts(ms: int) -> str:
    if ms <= 0:
        return "—"
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _spot_perp_closed_rows(data_root: Path) -> list[dict[str, Any]]:
    sp_trades = read_parquet_cached(data_root / "hl_spot_perp_paper" / "trades.parquet")
    rows: list[dict[str, Any]] = []
    if sp_trades is not None and not sp_trades.empty and "action" in sp_trades.columns:
        open_ts_by_sym: dict[str, int] = {}
        open_cost_by_sym: dict[str, float] = {}
        for row in sp_trades.to_dict("records"):
            act = str(row.get("action") or "").upper()
            sym = str(row.get("base_symbol") or row.get("coin") or "UNKNOWN")
            t_ms = int(_sf(row.get("tick_ms"), _sf(row.get("ts_ms"), 0.0)))
            if act == "OPEN":
                open_ts_by_sym[sym] = t_ms
                open_cost_by_sym[sym] = abs(_sf(row.get("cost_usd"), 0.0))
            elif act == "CLOSE":
                o_ts = open_ts_by_sym.get(sym, 0)
                hrs_raw = row.get("hours_held")
                hrs = _sf(hrs_raw, (t_ms - o_ts) / 3_600_000.0 if (o_ts > 0 and t_ms > o_ts) else 0.0)
                exit_c = abs(_sf(row.get("cost_usd"), 0.0))
                rt_c = _sf(row.get("round_trip_cost_usd"), open_cost_by_sym.get(sym, exit_c) + exit_c)
                has_net = row.get("final_net_pnl_usd") is not None and not pd.isna(row.get("final_net_pnl_usd"))
                row_fund = row.get("funding_pnl_usd") if row.get("funding_pnl_usd") is not None and not pd.isna(row.get("funding_pnl_usd")) else row.get("cum_funding_usd")
                row_basis = row.get("basis_pnl_usd") if row.get("basis_pnl_usd") is not None and not pd.isna(row.get("basis_pnl_usd")) else row.get("cum_basis_mtm_usd")
                row_collat = row.get("collateral_yield_usd") if row.get("collateral_yield_usd") is not None and not pd.isna(row.get("collateral_yield_usd")) else row.get("cum_collateral_yield_usd")
                if has_net:
                    net_v = _sf(row.get("final_net_pnl_usd"), 0.0)
                elif row.get("net_pnl_usd") is not None and not pd.isna(row.get("net_pnl_usd")):
                    net_v = _sf(row.get("net_pnl_usd"), 0.0)
                elif row_fund is not None and not pd.isna(row_fund):
                    net_v = _sf(row_fund, 0.0) + _sf(row_basis, 0.0) + _sf(row_collat, 0.0) - rt_c
                else:
                    net_v = None
                flag = row.get("paid_back")
                paid_ok = net_v >= 0.0 if net_v is not None else flag is not None and not pd.isna(flag) and bool(flag)
                rows.append(
                    {
                        "_ts_ms": t_ms,
                        "strategy_id": "spot_perp_paper",
                        "strategy_label_en": "Spot + Perp",
                        "strategy_label_ru": "Спот + Перп",
                        "symbol": sym,
                        "closed_at_utc": str(row.get("observed_at_utc") or _fmt_ts(t_ms)),
                        "hours_held": round(max(0.0, hrs), 1),
                        "round_trip_cost_usd": round(rt_c, 2),
                        "net_pnl_usd": round(net_v, 2) if net_v is not None else None,
                        "paid_back": paid_ok,
                        "reason": _clean_opt_str(row.get("reason")) or _clean_opt_str(row.get("exit_reason")) or "exit",
                    }
                )
    return rows


def _spot_perp_realized_pnl(
    sp_state: dict[str, Any] | None, sp_closed_rows: list[dict[str, Any]], sp_closed_cnt: int
) -> float | None:
    """Sum of the journal when every row has its net; else what the state's totals leave after the open positions."""
    sp_has_row_net = any(r["net_pnl_usd"] is not None for r in sp_closed_rows)
    sp_has_missing_row_net = any(r["net_pnl_usd"] is None for r in sp_closed_rows)
    sp_state_has_cum = isinstance(sp_state, dict) and (
        sp_state.get("cum_costs_usd") is not None or sp_state.get("cum_funding_usd") is not None
    )
    if sp_has_row_net and not sp_has_missing_row_net:
        return round(sum(r["net_pnl_usd"] for r in sp_closed_rows if r["net_pnl_usd"] is not None), 2)
    if sp_closed_cnt > 0 and sp_state_has_cum and sp_state is not None:
        sp_open_pos = _extract_positions_list(sp_state.get("positions"))
        open_f = sum(_sf(p.get("cum_funding_usd"), 0.0) for _, p in sp_open_pos)
        open_b = sum(_sf(p.get("cum_basis_mtm_usd"), 0.0) for _, p in sp_open_pos)
        open_y = sum(_sf(p.get("cum_collateral_yield_usd"), 0.0) for _, p in sp_open_pos)
        open_c = sum(abs(_sf(p.get("cum_cost_usd"), _sf(p.get("entry_cost_usd"), 0.0))) for _, p in sp_open_pos)
        closed_f = _sf(sp_state.get("cum_funding_usd"), 0.0) - open_f
        closed_b = _sf(sp_state.get("cum_basis_mtm_usd"), 0.0) - open_b
        closed_y = _sf(sp_state.get("cum_collateral_yield_usd"), 0.0) - open_y
        closed_c = max(0.0, abs(_sf(sp_state.get("cum_costs_usd"), 0.0)) - open_c)
        return round(closed_f + closed_b + closed_y - closed_c, 2)
    if sp_has_row_net:
        return round(sum(r["net_pnl_usd"] for r in sp_closed_rows if r["net_pnl_usd"] is not None), 2)
    return None


def _pair_closed_rows(
    data_root: Path, folder: str, *, st_id: str, short_en: str, short_ru: str
) -> list[dict[str, Any]]:
    """Closes of a pair book; what its partial closes booked before counts towards the final one."""
    tr_df = read_parquet_cached(data_root / folder / "trades.parquet")
    rows: list[dict[str, Any]] = []
    if tr_df is not None and not tr_df.empty and "action" in tr_df.columns:
        open_cost_map: dict[str, float] = {}
        open_ts_map: dict[str, int] = {}
        partial_net_map: dict[str, float] = {}
        partial_rt_map: dict[str, float] = {}
        for row in tr_df.to_dict("records"):
            act = str(row.get("action") or "").upper()
            sym = str(row.get("pair") or row.get("base_symbol") or row.get("coin") or "UNKNOWN")
            t_ms = int(_sf(row.get("ts_ms"), _sf(row.get("tick_ms"), 0.0)))
            if act == "OPEN":
                open_cost_map[sym] = abs(_sf(row.get("cost_usd"), 0.0))
                partial_net_map[sym] = 0.0
                partial_rt_map[sym] = 0.0
                if t_ms > 0:
                    open_ts_map[sym] = t_ms
            elif act == "PARTIAL_CLOSE":
                partial_net_map[sym] = partial_net_map.get(sym, 0.0) + _sf(row.get("final_net_pnl_usd"), 0.0)
                raw_p_rt = row.get("round_trip_cost_usd")
                p_cost = abs(_sf(row.get("cost_usd"), 0.0))
                partial_rt_map[sym] = partial_rt_map.get(sym, 0.0) + (
                    abs(_sf(raw_p_rt, 0.0))
                    if (raw_p_rt is not None and not pd.isna(raw_p_rt))
                    else p_cost
                )
            elif act == "CLOSE":
                o_ts = open_ts_map.get(sym, 0)
                raw_hrs = row.get("hours_held")
                hrs_fallback = (t_ms - o_ts) / 3_600_000.0 if (o_ts > 0 and t_ms > o_ts) else 0.0
                hrs = max(0.0, _sf(raw_hrs, hrs_fallback) if (raw_hrs is not None and not pd.isna(raw_hrs)) else hrs_fallback)
                exit_c = abs(_sf(row.get("cost_usd"), 0.0))
                raw_rt = row.get("round_trip_cost_usd")
                rt_c = (
                    abs(_sf(raw_rt, 0.0))
                    if (raw_rt is not None and not pd.isna(raw_rt))
                    else (open_cost_map.get(sym, exit_c) + exit_c)
                ) + partial_rt_map.pop(sym, 0.0)
                net_v = _sf(row.get("final_net_pnl_usd"), 0.0) + partial_net_map.pop(sym, 0.0)
                paid_ok = net_v >= -1e-6
                rows.append(
                    {
                        "_ts_ms": t_ms,
                        "strategy_id": st_id,
                        "strategy_label_en": short_en,
                        "strategy_label_ru": short_ru,
                        "symbol": sym,
                        "closed_at_utc": _fmt_ts(t_ms),
                        "hours_held": round(hrs, 1),
                        "round_trip_cost_usd": round(rt_c, 2),
                        "net_pnl_usd": round(net_v, 2),
                        "paid_back": paid_ok,
                        "reason": _clean_opt_str(row.get("exit_reason")) or _clean_opt_str(row.get("reason")) or "apr_decay",
                    }
                )
    return rows


def _testnet_closed_rows(tn_per_coin: list[Any]) -> list[dict[str, Any]]:
    """Coins traded on Live Testnet ALO that are flat now."""
    rows: list[dict[str, Any]] = []
    for pc in tn_per_coin:
        if not isinstance(pc, dict):
            continue
        pos_sz = _sf(pc.get("position_sz"), 0.0)
        fills_cnt = int(_sf(pc.get("fills_count"), 0.0))
        c_net = _sf(pc.get("net_pnl_usd"), 0.0)
        c_fees = abs(_sf(pc.get("fees_usd"), 0.0))
        if abs(pos_sz) <= 1e-12 and (fills_cnt > 0 or abs(c_net) > 0.005 or c_fees > 0.005):
            c_sym = str(pc.get("coin") or "UNKNOWN")
            rows.append(
                {
                    "_ts_ms": 0,
                    "strategy_id": "testnet_alo_live",
                    "strategy_label_en": "Live Testnet ALO",
                    "strategy_label_ru": "Живой Testnet ALO",
                    "symbol": c_sym,
                    "closed_at_utc": "Closed",
                    "hours_held": None,
                    "round_trip_cost_usd": round(c_fees, 2),
                    "net_pnl_usd": round(c_net, 2),
                    "paid_back": c_net >= 0.0,
                    "reason": "rebalance_close",
                }
            )
    return rows


def _build_closed_deals_analytics(
    data_root: Path,
    *,
    sp_state: dict[str, Any] | None,
    cd_state: dict[str, Any] | None,
    h3_state: dict[str, Any] | None,
    tn_per_coin: list[Any],
    sp_tag: str,
    cd_tag: str,
    h3_tag: str,
    tn_tag: str,
    cx_state: dict[str, Any] | None = None,
    sa_state: dict[str, Any] | None = None,
    cx_tag: str = "$100k",
    sa_tag: str = "$100k",
    paper_closed_rows_out: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Summarize closed-deal payback hit-rates and recent round-trips across ledgers."""
    summaries: list[dict[str, Any]] = []
    recent: list[dict[str, Any]] = []

    # 1. Spot + Perp closed deals
    sp_closed_rows = _spot_perp_closed_rows(data_root)
    sp_closed_cnt = max(len(sp_closed_rows), int(_sf((sp_state or {}).get("closed_positions_count"), 0.0)))
    sp_paid_cnt = paid_back_count(sp_closed_rows, sp_closed_cnt, sp_state)
    sp_real_pnl = _spot_perp_realized_pnl(sp_state, sp_closed_rows, sp_closed_cnt)
    summaries.append(
        {
            "strategy_id": "spot_perp_paper",
            "label_en": f"Spot + Perp ({sp_tag})",
            "label_ru": f"Спот + Перп ({sp_tag})",
            "closed_count": sp_closed_cnt,
            "paid_back_count": sp_paid_cnt,
            "payback_hit_rate_pct": round((sp_paid_cnt / sp_closed_cnt) * 100.0, 1) if sp_closed_cnt > 0 else None,
            "avg_hold_hours": round(sum(r["hours_held"] for r in sp_closed_rows) / len(sp_closed_rows), 1)
            if sp_closed_rows
            else None,
            "realized_net_pnl_usd": sp_real_pnl,
        }
    )
    recent.extend(sp_closed_rows)
    if paper_closed_rows_out is not None:
        paper_closed_rows_out.extend(sp_closed_rows)

    # 2. Cross-DEX, 3. HIP-3, and optional CEXxDEX / Stat-Arb closed deals
    pair_specs: list[tuple[str, str, dict[str, Any] | None, str, str, str, str]] = [
        (
            "cross_dex_paper",
            "hl_cross_dex_paper",
            cd_state,
            f"Cross-DEX HL×Lighter×Ext ({cd_tag})",
            f"Кросс-DEX HL×Lighter×Ext ({cd_tag})",
            "Cross-DEX HL×Lighter×Ext",
            "Кросс-DEX HL×Lighter×Ext",
        ),
        (
            "hip3_paper",
            "hl_hip3_paper",
            h3_state,
            f"HIP-3 Cross-Builder ({h3_tag})",
            f"HIP-3 Меж-площадочный ({h3_tag})",
            "HIP-3 Cross-Builder",
            "HIP-3 Меж-площадочный",
        ),
    ]
    if isinstance(cx_state, dict):
        pair_specs.append(
            (
                "cex_dex_paper",
                "hl_cex_dex_paper",
                cx_state,
                f"CEX×DEX HL×OKX/Bybit/Bin ({cx_tag})",
                f"CEX×DEX HL×OKX/Bybit/Bin ({cx_tag})",
                "CEX×DEX HL×OKX/Bybit/Bin",
                "CEX×DEX HL×OKX/Bybit/Bin",
            )
        )
    if isinstance(sa_state, dict):
        pair_specs.append(
            (
                "stat_arb_paper",
                "hl_stat_arb_paper",
                sa_state,
                f"Stat-Arb Pairs ({sa_tag})",
                f"Стат-арбитраж пар ({sa_tag})",
                "Stat-Arb Pairs",
                "Стат-арбитраж пар",
            )
        )
    for st_id, folder, st_doc, lbl_en, lbl_ru, short_en, short_ru in pair_specs:
        c_rows = _pair_closed_rows(data_root, folder, st_id=st_id, short_en=short_en, short_ru=short_ru)
        closed_cnt = max(len(c_rows), int(_sf((st_doc or {}).get("closed_pairs_count"), 0.0)))
        paid_cnt = paid_back_count(c_rows, closed_cnt, st_doc)
        summaries.append(
            {
                "strategy_id": st_id,
                "label_en": lbl_en,
                "label_ru": lbl_ru,
                "closed_count": closed_cnt,
                "paid_back_count": paid_cnt,
                "payback_hit_rate_pct": round((paid_cnt / closed_cnt) * 100.0, 1) if closed_cnt > 0 else None,
                "avg_hold_hours": round(sum(r["hours_held"] for r in c_rows) / len(c_rows), 1) if c_rows else None,
                "realized_net_pnl_usd": round(sum(r["net_pnl_usd"] for r in c_rows if r["net_pnl_usd"] is not None), 2)
                if c_rows
                else None,
            }
        )
        recent.extend(c_rows)
        if paper_closed_rows_out is not None:
            paper_closed_rows_out.extend(c_rows)

    # 4. Closed coins on Live Testnet ALO
    tn_closed = _testnet_closed_rows(tn_per_coin)
    tn_paid = sum(1 for r in tn_closed if r["paid_back"])
    summaries.append(
        {
            "strategy_id": "testnet_alo_live",
            "label_en": f"Live Testnet ALO ({tn_tag})",
            "label_ru": f"Живой Testnet ALO ({tn_tag})",
            "closed_count": len(tn_closed),
            "paid_back_count": tn_paid,
            "payback_hit_rate_pct": round((tn_paid / len(tn_closed)) * 100.0, 1) if tn_closed else None,
            "avg_hold_hours": None,
            "realized_net_pnl_usd": round(sum(r["net_pnl_usd"] for r in tn_closed if r["net_pnl_usd"] is not None), 2)
            if tn_closed
            else None,
        }
    )
    recent.extend(tn_closed)

    recent.sort(key=lambda r: (int(r.get("_ts_ms") or 0), abs(_sf(r.get("net_pnl_usd"), 0.0))), reverse=True)
    clean_recent = [{k: v for k, v in r.items() if k != "_ts_ms"} for r in recent[:12]]
    return summaries, clean_recent
