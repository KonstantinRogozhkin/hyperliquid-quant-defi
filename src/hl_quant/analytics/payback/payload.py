"""Assembly of the payback report: books, fund, Testnet, then the sections built on top of them."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from hl_quant.analytics.payback.alpha_books import metamodel_report, other_sleeves, stat_arb_report
from hl_quant.analytics.payback.carry_books import cex_dex_report, cross_dex_report, hip3_report, spot_perp_report
from hl_quant.analytics.payback.churn import churn_detectors
from hl_quant.analytics.payback.closed_deals import _build_closed_deals_analytics
from hl_quant.analytics.payback.fund import FundReport, fund_report
from hl_quant.analytics.payback.go_live_gate import _build_go_live_gate
from hl_quant.analytics.payback.history import _ticks_max_drawdown_pct
from hl_quant.analytics.payback.model import CardBooks, PaybackInputs, PaybackReaders, Row, load_payback_inputs
from hl_quant.analytics.payback.rows import (
    EXPERIMENTAL_STRATEGY_IDS,
    SANDBOX_PAPER_STRATEGY_IDS,
    _extract_positions_list,
)
from hl_quant.analytics.payback.testnet import live_testnet_report, mm_queue_report
from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.common.num import lenient_float as _sf
from hl_quant.common.portfolio_store import portfolio_store


def _build_boros_locks(ov: dict[str, Any], sp_pos_list: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    """Extract actionable Pendle Boros fixed-rate funding lock markets for HL carry underlyings."""
    boros_doc = dict_or_empty(ov.get("boros"))
    markets = boros_doc["markets"] if isinstance(boros_doc.get("markets"), list) else []
    held_syms = {sym.upper() for sym, _ in sp_pos_list}
    locks: list[dict[str, Any]] = []
    for m in markets:
        if not isinstance(m, dict):
            continue
        if m.get("is_spread_market") or not m.get("is_hyperliquid", True):
            continue
        bid_apr = m.get("best_bid_apr_pct")
        if bid_apr is None or _sf(bid_apr, 0.0) <= 1.0:
            continue
        und = str(m.get("underlying") or "").upper()
        fl_apr = _sf(m.get("floating_apr_pct"), 0.0)
        fx_apr = _sf(bid_apr, 0.0)
        days_m = _sf(m.get("days_to_maturity"), 0.0)
        if days_m < 2.0:
            continue
        edge = fx_apr - fl_apr
        is_held = und in held_syms
        locks.append(
            {
                "market_id": int(_sf(m.get("market_id"), 0.0)),
                "underlying": und,
                "symbol": str(m.get("name") or m.get("symbol") or und),
                "days_to_maturity": round(days_m, 1),
                "fixed_bid_apr_pct": round(fx_apr, 2),
                "floating_apr_pct": round(fl_apr, 2),
                "lock_edge_pct": round(edge, 2),
                "held_in_spot_perp": is_held,
                "note_en": (
                    f"Locks +{fx_apr:.2f}% fixed APR for {days_m:.0f}d ({edge:+.2f}% vs floating) — eliminates funding-flip risk."
                ),
                "note_ru": (
                    f"Фиксирует +{fx_apr:.2f}% годовых на {days_m:.0f} дн. ({edge:+.2f}% к плавающей) — убирает риск смены знака фандинга."
                ),
            }
        )
    locks.sort(key=lambda r: (1 if r["held_in_spot_perp"] else 0, r["fixed_bid_apr_pct"]), reverse=True)
    return locks[:6]


def _allocated_sleeves(inp: PaybackInputs) -> tuple[set[str], set[str]]:
    """Sleeves the fund holds (over $1 or 0.01%), and those it targets and holds at zero."""
    autopilot = inp.fund.state
    allocated_sleeves: set[str] = set()
    zero_target_sleeves: set[str] = set()
    raw_ap_state = read_json_safe(portfolio_store(inp.data_root).state) or {}
    for alloc_map in (
        (autopilot.get("sleeve_allocations_usd") if isinstance(autopilot, dict) else None),
        raw_ap_state.get("sleeve_allocations_usd"),
    ):
        if isinstance(alloc_map, dict):
            for k_sl, v_usd in alloc_map.items():
                if _sf(v_usd, 0.0) > 1.0:
                    allocated_sleeves.add(str(k_sl))
    if isinstance(autopilot, dict) and isinstance(autopilot.get("sleeves"), list):
        for sl_row in autopilot["sleeves"]:
            if not isinstance(sl_row, dict):
                continue
            sl_name = str(sl_row.get("name") or "")
            if (
                _sf(sl_row.get("allocation_usd"), 0.0) > 1.0
                or _sf(sl_row.get("actual_weight_pct"), 0.0) > 0.01
                or _sf(sl_row.get("target_weight_pct"), 0.0) > 0.01
            ):
                allocated_sleeves.add(sl_name)
            elif (
                sl_name
                and _sf(sl_row.get("target_weight_pct"), 0.0) <= 0.0
                and _sf(sl_row.get("actual_weight_pct"), 0.0) <= 0.0
            ):
                zero_target_sleeves.add(sl_name)
    return allocated_sleeves, zero_target_sleeves


def _go_live_gate(
    inp: PaybackInputs,
    *,
    cards: list[Row],
    closed_summary: list[Row],
    churn: list[Row],
    paper_closed_rows: list[Row],
    fund: FundReport,
    excluded_strategy_ids: set[str] | frozenset[str],
) -> dict[str, Any]:
    ov = inp.overview
    ap_ticks_mdd = _ticks_max_drawdown_pct(inp.fund.ticks, starting_capital_usd=fund.start)
    recon_bridge_for_gate: dict[str, Any] | None = (
        ov["reconciliation_bridge"] if isinstance(ov.get("reconciliation_bridge"), dict) else None
    )
    if recon_bridge_for_gate is None and (inp.data_root / "hl_testnet_attribution" / "attribution.json").is_file():
        try:
            recon_bridge_for_gate = inp.readers.live_reconciliation_bridge(inp.data_root)
        except Exception:
            recon_bridge_for_gate = None
    return _build_go_live_gate(
        cards,
        closed_summary,
        churn,
        ov,
        rolling_paper_deals=paper_closed_rows,
        now_ms=inp.now_ms,
        excluded_strategy_ids=excluded_strategy_ids,
        testnet_risk=inp.testnet_risk,
        autopilot_max_dd_pct=ap_ticks_mdd,
        reconciliation_bridge=recon_bridge_for_gate,
    )


def assemble_payback_payload(
    data_root: Path, overview: dict[str, Any], *, now: datetime, readers: PaybackReaders
) -> dict[str, Any]:
    """The payload of ``GET /api/v1/payback`` from a loaded overview; see ``hl_quant.hl_payback``."""
    inp = load_payback_inputs(data_root, overview, now=now, readers=readers)
    spot_perp, cross_dex, hip3 = spot_perp_report(inp), cross_dex_report(inp), hip3_report(inp)
    cex_dex, pace = cex_dex_report(inp)
    stat_arb, stat_arb_price_pnl = stat_arb_report(inp)
    metamodel, metamodel_disabled = metamodel_report(inp)
    books = CardBooks(spot_perp, cross_dex, hip3, cex_dex, stat_arb, metamodel)
    open_positions = [row for report in books.present() for row in report.deals]

    other = other_sleeves(inp)
    if stat_arb is not None:
        other.price_pnl_usd[str(stat_arb.card["strategy_id"])] = stat_arb_price_pnl
    fund = fund_report(inp, books, pace, other, open_positions)
    testnet = live_testnet_report(inp)
    open_positions.extend(testnet.deals)
    strategies = [fund.card, *(report.card for report in books.present()), testnet.card]
    mm_queue = mm_queue_report(inp)
    if mm_queue is not None:
        open_positions.extend(mm_queue.deals)
        strategies.append(mm_queue.card)

    churn = churn_detectors(
        inp, fund=fund, cards=books, metamodel_disabled=metamodel_disabled, testnet=testnet, mm_queue=mm_queue
    )
    paper_closed_rows: list[Row] = []
    closed_summary, recent_closed_deals = _build_closed_deals_analytics(
        data_root,
        sp_state=inp.spot_perp.state,
        cd_state=inp.cross_dex.state,
        h3_state=inp.hip3.state,
        tn_per_coin=inp.testnet_per_coin,
        sp_tag=spot_perp.tag,
        cd_tag=cross_dex.tag,
        h3_tag=hip3.tag,
        tn_tag=testnet.tag,
        cx_state=inp.cex_dex.state,
        sa_state=inp.stat_arb.state,
        cx_tag=cex_dex.tag if cex_dex is not None else "",
        sa_tag=stat_arb.tag if stat_arb is not None else "",
        paper_closed_rows_out=paper_closed_rows,
    )
    boros_locks = _build_boros_locks(inp.overview, _extract_positions_list((inp.spot_perp.state or {}).get("positions")))

    # Dynamically graduate any experimental sleeve into Core if Autopilot actually allocates >$1 (>0.01%) to it
    allocated_sleeves, zero_target_sleeves = _allocated_sleeves(inp)
    go_live_gate = _go_live_gate(
        inp,
        cards=strategies,
        closed_summary=closed_summary,
        churn=churn,
        paper_closed_rows=paper_closed_rows,
        fund=fund,
        excluded_strategy_ids=(SANDBOX_PAPER_STRATEGY_IDS | zero_target_sleeves) - allocated_sleeves,
    )

    effective_exp_ids = set(EXPERIMENTAL_STRATEGY_IDS)
    if "metamodel_paper" in allocated_sleeves:
        effective_exp_ids.discard("metamodel_paper")
    if "mm_paper_queue" in allocated_sleeves or "mm_as_sleeve" in allocated_sleeves:
        effective_exp_ids.discard("mm_paper_queue")

    for rows in (strategies, open_positions, churn, closed_summary, recent_closed_deals):
        for row in rows:
            row["is_experimental"] = bool(row.get("strategy_id") in effective_exp_ids)

    return {
        "generated_at_utc": now.strftime("%Y-%m-%d %H:%M UTC"),
        "primary_strategy_id": "autopilot",
        "strategies": strategies,
        "open_positions": open_positions,
        "fund_positions": fund.fund_positions,
        "churn_detectors": churn,
        "closed_summary": closed_summary,
        "recent_closed_deals": recent_closed_deals,
        "boros_locks": boros_locks,
        "go_live_gate": go_live_gate,
    }
