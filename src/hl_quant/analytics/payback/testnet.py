"""Live Testnet ALO and the paper MM queue in the payback report."""

from __future__ import annotations

from typing import Any, NamedTuple

from hl_quant.analytics._shared import is_dry_run_audit_rec
from hl_quant.analytics.payback.history import (
    _build_testnet_usd_history,
    _build_usd_history_from_ticks,
    _testnet_open_lot_stats,
)
from hl_quant.analytics.payback.model import PaybackInputs, Row
from hl_quant.analytics.payback.rows import _deal_payback_pct, _finalize_strategy_row, _fmt_cap_tag
from hl_quant.common.io import read_json_safe
from hl_quant.common.num import lenient_float as _sf
from hl_quant.common.parquet import read_parquet_cached
from hl_quant.portfolio.sleeve_ledger_costs import _ticks_observed_days

_LotStats = dict[str, tuple[float | None, float]]


class LiveTestnetReport(NamedTuple):
    tag: str
    card: Row
    deals: list[Row]
    capital_base: float
    equity: float
    days: float
    daily_carry: float
    daily_fees: float


class MmQueueReport(NamedTuple):
    tag: str
    card: Row
    deals: list[Row]
    days: float
    daily_pnl: float
    fills: int
    fill_weighted_markout_bps: float


def _risk_is_newer(inp: PaybackInputs) -> bool:
    tn_attr, tn_risk = inp.testnet_attribution, inp.testnet_risk
    tn_attr_ts = int(_sf((tn_attr or {}).get("observed_at_ms"), 0.0))
    tn_risk_ts = int(_sf((tn_risk or {}).get("observed_at_ms"), 0.0))
    return tn_risk is not None and tn_risk_ts >= tn_attr_ts and _sf(tn_risk.get("equity_usd"), 0.0) > 0


def _testnet_capital_base(inp: PaybackInputs, tn_risk_newer: bool) -> float:
    """Deposits less withdrawals when known, else the best recorded capital base, else $1000."""
    tn_attr, tn_risk, tn_hwm = inp.testnet_attribution, inp.testnet_risk, inp.testnet_hwm
    tn_audit_recent = inp.testnet_audit_recent
    tn_net_flow_cand = 0.0
    if tn_risk_newer and isinstance(tn_risk, dict) and tn_risk.get("net_external_flow_usd") is not None:
        tn_net_flow_cand = _sf(tn_risk.get("net_external_flow_usd"), 0.0)
    elif isinstance(tn_attr, dict) and tn_attr.get("net_external_flow_usd") is not None:
        tn_net_flow_cand = _sf(tn_attr.get("net_external_flow_usd"), 0.0)
    elif tn_hwm.get("net_external_flow_usd") is not None:
        tn_net_flow_cand = _sf(tn_hwm.get("net_external_flow_usd"), 0.0)

    if tn_net_flow_cand > 0.0:
        tn_cap_base = tn_net_flow_cand
    else:
        tn_cap_base = max(
            0.0,
            _sf((tn_attr or {}).get("deposited_capital_usd"), 0.0),
            _sf((tn_risk or {}).get("capital_base_usd"), 0.0),
            _sf(tn_hwm.get("capital_base_usd"), 0.0),
            _sf(tn_hwm.get("initial_capital_usd"), 0.0),
        )
    if tn_cap_base <= 0 and tn_audit_recent:
        for r_aud in tn_audit_recent:
            if isinstance(r_aud, dict) and not is_dry_run_audit_rec(r_aud) and _sf(r_aud.get("capital_base_usd"), 0.0) > 0:
                tn_cap_base = _sf(r_aud.get("capital_base_usd"), 0.0)
                break
    if tn_cap_base <= 0 and isinstance(tn_attr, dict) and _sf(tn_attr.get("equity_usd"), 0.0) > 0 and tn_attr.get("net_attributed_pnl_usd") is not None:
        tn_cap_base = max(1.0, _sf(tn_attr.get("equity_usd"), 0.0) - _sf(tn_attr.get("net_attributed_pnl_usd"), 0.0))
    if tn_cap_base <= 0:
        tn_cap_base = 1_000.0
    return tn_cap_base


def _deals_from_risk(risk_per_coin: list[Any], attr_by_coin: dict[str, Row], lots: _LotStats) -> tuple[list[Row], float]:
    """Open coins and their notional from the risk snapshot, which carries marks and funding."""
    deals: list[Row] = []
    tn_active_ntl = 0.0
    for rc in risk_per_coin:
        if not isinstance(rc, dict):
            continue
        szi = _sf(rc.get("szi"), 0.0)
        pos_usd = abs(_sf(rc.get("notional_usd"), 0.0))
        if abs(szi) <= 1e-12 or pos_usd <= 0.01:
            continue
        tn_active_ntl += pos_usd
        c_sym = str(rc.get("coin") or "UNKNOWN")
        pc_attr = attr_by_coin.get(c_sym, {})
        hrs_lot, lot_fees = lots.get(c_sym, (None, abs(_sf(pc_attr.get("fees_usd"), 0.0))))
        c_est_exit = pos_usd * 0.00015
        c_tot_c = lot_fees + c_est_exit
        c_fund = _sf(pc_attr.get("funding_pnl_usd"), 0.0)
        c_mtm = _sf(rc.get("unrealized_pnl_mark_usd"), 0.0)
        c_net = c_fund + c_mtm - lot_fees
        rem_c = max(0.0, c_tot_c - (c_fund + c_mtm))
        c_pb = _deal_payback_pct(c_tot_c, rem_c)
        raw_f_apr = rc.get("funding_apr_pct")
        dir_apr = ((-1.0 if szi > 0 else 1.0) * _sf(raw_f_apr, 0.0)) if raw_f_apr is not None else 0.0
        d_carry = pos_usd * (dir_apr / 100.0) / 365.0
        eta_h = round((rem_c / d_carry) * 24.0, 1) if rem_c > 0.001 and d_carry > 0.001 else (0.0 if rem_c <= 0.001 else None)
        lev_m = str(pc_attr.get("leverage_mode") or "cross")
        deals.append(
            {
                "strategy_id": "testnet_alo_live",
                "strategy_label_en": "Live Testnet ALO",
                "strategy_label_ru": "Живой Testnet ALO",
                "symbol": c_sym,
                "direction": ("Long Perp" if szi > 0 else "Short Perp") + f" ({lev_m})",
                "notional_usd": round(pos_usd, 2),
                "hours_held": hrs_lot,
                "entry_plus_exit_cost_usd": round(c_tot_c, 2),
                "earned_carry_usd": round(c_fund, 2),
                "basis_mtm_usd": round(c_mtm, 2),
                "net_pnl_usd": round(c_net, 2),
                "payback_pct": round(c_pb, 1),
                "carry_per_day_usd": round(d_carry, 2),
                "live_apr_pct": round(dir_apr, 2),
                "eta_breakeven_hours": eta_h,
                "status_code": "in_profit" if rem_c <= 0.001 else ("recovering" if eta_h is not None else "churn_exceeds_carry"),
                "status_en": "Net positive" if rem_c <= 0.001 else (f"~{eta_h:.0f}h left" if eta_h is not None else "Directional / Testnet book"),
                "status_ru": "В плюсе" if rem_c <= 0.001 else (f"~{eta_h:.0f} ч до нуля" if eta_h is not None else "Перекос стакана Testnet"),
            }
        )
    return deals, tn_active_ntl


def _deals_from_ledger(per_coin: list[Any], risk_by_coin: dict[str, Row], lots: _LotStats) -> tuple[list[Row], float]:
    """Open coins and their notional from the attribution ledger, when the risk snapshot is older or empty."""
    deals: list[Row] = []
    tn_active_ntl = 0.0
    for pc in per_coin:
        if not isinstance(pc, dict):
            continue
        pos_sz = _sf(pc.get("position_sz"), 0.0)
        pos_usd = abs(_sf(pc.get("position_usd"), 0.0))
        if abs(pos_sz) <= 1e-12 or pos_usd <= 0.01:
            continue
        tn_active_ntl += pos_usd
        c_sym = str(pc.get("coin") or "UNKNOWN")
        hrs_lot, lot_fees = lots.get(c_sym, (None, abs(_sf(pc.get("fees_usd"), 0.0))))
        c_est_exit = pos_usd * 0.00015
        c_tot_c = lot_fees + c_est_exit
        c_fund = _sf(pc.get("funding_pnl_usd"), 0.0)
        c_mtm = _sf(pc.get("unrealized_pnl_usd"), _sf(pc.get("realized_pnl_usd"), 0.0))
        c_net = _sf(pc.get("net_pnl_usd"), c_fund + c_mtm - lot_fees)
        rem_c = 0.0 if c_net >= 0 else max(0.0, c_tot_c - (c_fund + c_mtm))
        c_pb = _deal_payback_pct(c_tot_c, rem_c)
        rc_match = risk_by_coin.get(c_sym, {})
        raw_f_apr = rc_match.get("funding_apr_pct")
        dir_apr = ((-1.0 if pos_sz > 0 else 1.0) * _sf(raw_f_apr, 0.0)) if raw_f_apr is not None else 0.0
        d_carry = pos_usd * (dir_apr / 100.0) / 365.0
        deals.append(
            {
                "strategy_id": "testnet_alo_live",
                "strategy_label_en": "Live Testnet ALO",
                "strategy_label_ru": "Живой Testnet ALO",
                "symbol": c_sym,
                "direction": ("Long Perp" if pos_sz > 0 else "Short Perp") + f" ({pc.get('leverage_mode') or 'cross'})",
                "notional_usd": round(pos_usd, 2),
                "hours_held": hrs_lot,
                "entry_plus_exit_cost_usd": round(c_tot_c, 2),
                "earned_carry_usd": round(c_fund, 2),
                "basis_mtm_usd": round(c_mtm, 2),
                "net_pnl_usd": round(c_net, 2),
                "payback_pct": round(c_pb, 1),
                "carry_per_day_usd": round(d_carry, 2),
                "live_apr_pct": round(dir_apr, 2),
                "eta_breakeven_hours": 0.0 if c_net >= 0 else None,
                "status_code": "in_profit" if c_net >= 0 else "churn_exceeds_carry",
                "status_en": "Net positive" if c_net >= 0 else "Directional / Testnet book",
                "status_ru": "В плюсе" if c_net >= 0 else "Перекос стакана Testnet",
            }
        )
    return deals, tn_active_ntl


def live_testnet_report(inp: PaybackInputs) -> LiveTestnetReport:
    """Live Hyperliquid Testnet ALO."""
    tn_attr, tn_risk = inp.testnet_attribution, inp.testnet_risk
    tn_risk_newer = _risk_is_newer(inp)
    tn_cap_base = _testnet_capital_base(inp, tn_risk_newer)

    if tn_risk_newer:
        raw_tn_eq = _sf((tn_risk or {}).get("equity_usd"), tn_cap_base)
        tn_open_cnt = int(_sf((tn_risk or {}).get("open_positions"), _sf((tn_risk or {}).get("open_positions_count"), 0.0)))
    elif tn_attr is not None and _sf(tn_attr.get("equity_usd"), 0.0) > 0:
        raw_tn_eq = _sf(tn_attr.get("equity_usd"), tn_cap_base)
        tn_open_cnt = int(_sf(tn_attr.get("open_positions_count"), 0.0))
    else:
        raw_tn_eq = tn_cap_base
        tn_open_cnt = 0

    tn_eq = raw_tn_eq

    tn_fund = _sf((tn_attr or {}).get("funding_pnl_usd"), 0.0)
    tn_fees = abs(_sf((tn_attr or {}).get("fees_usd"), 0.0))
    tn_price_pnl = _sf((tn_attr or {}).get("realized_price_pnl_usd"), 0.0) + _sf((tn_attr or {}).get("unrealized_price_pnl_usd"), 0.0)
    tn_per_coin = inp.testnet_per_coin
    tn_risk_per_coin = (tn_risk or {})["per_coin"] if isinstance((tn_risk or {}).get("per_coin"), list) else []
    tn_lot_stats = _testnet_open_lot_stats(inp.testnet_fills, inp.now_ms)
    if tn_risk_newer and tn_risk_per_coin:
        deals, tn_active_ntl = _deals_from_risk(tn_risk_per_coin, _by_coin(tn_per_coin), tn_lot_stats)
    else:
        deals, tn_active_ntl = _deals_from_ledger(tn_per_coin, _by_coin(tn_risk_per_coin), tn_lot_stats)

    tn_hist, min_tn_ts_ms = _build_testnet_usd_history(
        inp.data_root,
        starting_capital_usd=tn_cap_base,
        current_equity_usd=tn_eq,
        now_utc=inp.now,
    )
    if min_tn_ts_ms > 0 and inp.now_ms > min_tn_ts_ms:
        tn_days = max(1.0 / 24.0, (inp.now_ms - min_tn_ts_ms) / 86_400_000.0)
    else:
        tn_days = max(1.0, float(max(1, len(tn_hist) - 1)))
    tn_daily_carry = tn_fund / tn_days
    tn_daily_fees = tn_fees / tn_days
    tn_exit_cost = tn_active_ntl * 0.00015
    tn_tag = _fmt_cap_tag(tn_cap_base)
    tn_row = _finalize_strategy_row(
        strategy_id="testnet_alo_live",
        label_en=f"Live Testnet ALO ({tn_tag})",
        label_ru=f"Живой Testnet ALO ({tn_tag})",
        category="Execution Validation",
        is_live=True,
        starting_capital_usd=tn_cap_base,
        current_equity_usd=tn_eq,
        sunk_entry_fees_usd=tn_fees,
        est_exit_cost_usd=tn_exit_cost,
        earned_carry_usd=tn_fund,
        basis_mtm_usd=tn_price_pnl,
        gross_carry_per_day_usd=tn_daily_carry,
        mgmt_fee_per_day_usd=0.0,
        ongoing_fee_burn_per_day_usd=tn_daily_fees,
        open_positions_count=tn_open_cnt,
        active_notional_usd=tn_active_ntl,
        reserve_notional_usd=0.0,
        target_working_apr_pct=15.0,
        conservative_apr_pct=8.0,
        history=tn_hist,
        now_utc=inp.now,
        days_observed=tn_days,
    )
    return LiveTestnetReport(
        tag=tn_tag,
        card=tn_row,
        deals=deals,
        capital_base=tn_cap_base,
        equity=tn_eq,
        days=tn_days,
        daily_carry=tn_daily_carry,
        daily_fees=tn_daily_fees,
    )


def _by_coin(rows: list[Any]) -> dict[str, Row]:
    return {str(row.get("coin")): row for row in rows if isinstance(row, dict) and row.get("coin")}


def mm_queue_report(inp: PaybackInputs) -> MmQueueReport | None:
    """Paper MM queue ($10k default), else the older Testnet MM session; ``None`` without per-coin summaries."""
    mm_sess: dict[str, Any] | None = None
    for cand in (
        inp.overview.get("mm_paper_queue"),
        read_json_safe(inp.data_root / "hl_mm_paper_queue" / "summary.json"),
        inp.overview.get("mm_session"),
        read_json_safe(inp.data_root / "hl_mm_testnet" / "summary.json"),
    ):
        if isinstance(cand, dict) and isinstance(cand.get("summaries"), dict) and cand["summaries"]:
            mm_sess = cand
            break
    if mm_sess is None:
        return None
    deals: list[Row] = []
    mm_q_start = _sf(mm_sess.get("starting_capital_usd"), 10_000.0)
    mm_q_eq = _sf(mm_sess.get("equity_usd"), mm_q_start)
    mm_q_sums = mm_sess["summaries"]
    mm_q_ntl = 0.0
    mm_q_pos_cnt = 0
    mm_q_fills = 0
    mm_q_w_mk = 0.0
    for c_sym, s_obj in mm_q_sums.items():
        if not isinstance(s_obj, dict):
            continue
        inv_u = abs(_sf(s_obj.get("inventory_usd"), 0.0))
        f_cnt = int(_sf(s_obj.get("fills_count"), 0.0))
        mk_bps = _sf(s_obj.get("vw_markout_5s_bps"), 0.0)
        c_pnl = _sf(s_obj.get("net_pnl_usd"), 0.0)
        mm_q_fills += f_cnt
        mm_q_w_mk += f_cnt * mk_bps
        if inv_u > 0.01:
            mm_q_pos_cnt += 1
            mm_q_ntl += inv_u
            deals.append(
                {
                    "strategy_id": "mm_paper_queue",
                    "strategy_label_en": "Paper MM Queue (AS)",
                    "strategy_label_ru": "Paper MM (AS стакан)",
                    "symbol": str(c_sym),
                    "direction": f"AS Queue ({f_cnt} fills · {mk_bps:+.1f} bps 5s)",
                    "notional_usd": round(inv_u, 2),
                    "hours_held": None,
                    "entry_plus_exit_cost_usd": 0.0,
                    "earned_carry_usd": 0.0,
                    "basis_mtm_usd": round(c_pnl, 2),
                    "net_pnl_usd": round(c_pnl, 2),
                    "payback_pct": 100.0 if c_pnl >= 0 else 0.0,
                    "carry_per_day_usd": 0.0,
                    "live_apr_pct": 0.0,
                    "eta_breakeven_hours": 0.0 if c_pnl >= 0 else None,
                    "status_code": "in_profit" if c_pnl >= 0 else "churn_exceeds_carry",
                    "status_en": "Positive markout" if c_pnl >= 0 else "Adverse markout",
                    "status_ru": "Плюсовой маркаут" if c_pnl >= 0 else "Отриц. маркаут",
                }
            )
    pq_ticks_path = inp.data_root / "hl_mm_paper_queue" / "ticks.parquet"
    mm_q_ticks_df = read_parquet_cached(
        pq_ticks_path if pq_ticks_path.is_file() else (inp.data_root / "hl_mm_testnet" / "ticks.parquet")
    )
    mm_q_days = max(1.0 / 24.0, _ticks_observed_days(mm_q_ticks_df))
    mm_q_net_pnl = mm_q_eq - mm_q_start
    mm_q_daily = mm_q_net_pnl / max(mm_q_days, 1.0)
    mm_q_tag = _fmt_cap_tag(mm_q_start)
    mm_q_row = _finalize_strategy_row(
        strategy_id="mm_paper_queue",
        label_en=f"Paper MM Queue ({mm_q_tag})",
        label_ru=f"Paper MM стакан ({mm_q_tag})",
        category="Experiments (0% Weight)",
        is_live=False,
        starting_capital_usd=mm_q_start,
        current_equity_usd=mm_q_eq,
        sunk_entry_fees_usd=0.0,
        est_exit_cost_usd=0.0,
        earned_carry_usd=max(0.0, mm_q_net_pnl),
        basis_mtm_usd=min(0.0, mm_q_net_pnl),
        gross_carry_per_day_usd=max(0.0, mm_q_daily),
        mgmt_fee_per_day_usd=0.0,
        ongoing_fee_burn_per_day_usd=abs(min(0.0, mm_q_daily)),
        open_positions_count=mm_q_pos_cnt,
        active_notional_usd=mm_q_ntl,
        reserve_notional_usd=0.0,
        target_working_apr_pct=12.0,
        conservative_apr_pct=5.0,
        history=_build_usd_history_from_ticks(
            mm_q_ticks_df,
            starting_capital_usd=mm_q_start,
            current_equity_usd=mm_q_eq,
            eq_col_candidates=("equity_usd",),
            now_utc=inp.now,
        ),
        now_utc=inp.now,
        days_observed=mm_q_days,
    )
    return MmQueueReport(
        tag=mm_q_tag,
        card=mm_q_row,
        deals=deals,
        days=mm_q_days,
        daily_pnl=mm_q_daily,
        fills=mm_q_fills,
        fill_weighted_markout_bps=mm_q_w_mk,
    )
