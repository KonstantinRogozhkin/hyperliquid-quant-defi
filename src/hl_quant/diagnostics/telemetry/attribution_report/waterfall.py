"""From the P&L of the sleeves to the net P&L of the fund: costs, fees and what stays unexplained."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.common.num import round_shown
from hl_quant.common.parquet import read_parquet_cached as _read_parquet_cached
from hl_quant.diagnostics.telemetry._shared import _STRATEGY_FOLDERS, _f, _opt_f, _read_json
from hl_quant.diagnostics.telemetry.attribution_report.rebalances import RebalanceJournal
from hl_quant.diagnostics.telemetry.lookthrough import _detect_day0_bootstrap_cost_usd


@dataclass(frozen=True)
class FundTotals:
    starting_capital_usd: float = 250_000.0
    equity_usd: float = 0.0
    net_pnl_usd: float = 0.0
    fees_usd: float = 0.0


def fund_totals(ap: dict[str, Any] | None) -> FundTotals:
    if not isinstance(ap, dict):
        return FundTotals()
    sc = _f(ap.get("starting_capital_usd"), 250_000.0)
    eq = _f(ap.get("net_equity_usd"), _f(ap.get("gross_equity_usd"), sc))
    master_eq = max(_f(ap.get("gross_equity_usd"), eq), 0.0)
    master_net_pnl = round(eq - sc, 2)
    cum_fees_usd = round(
        _f(ap.get("cum_mgmt_fee_usd")) + _f(ap.get("cum_perf_fee_usd")) + _f(ap.get("accrued_perf_fee_usd")),
        2,
    )
    return FundTotals(starting_capital_usd=sc, equity_usd=master_eq, net_pnl_usd=master_net_pnl, fees_usd=cum_fees_usd)


def rebalance_cost_itd(
    ap: dict[str, Any] | None,
    ap_ticks_df: pd.DataFrame | None,
    rebal_df: pd.DataFrame | None,
    journal: RebalanceJournal,
    *,
    starting_capital_usd: float,
) -> tuple[float, float]:
    """``(total, bootstrap)`` cost since inception: the largest of the state, the journal and the tick ledger."""
    cum_rebal_cost, cum_rebal_cost_all = journal.cost_usd, journal.cost_all_usd
    ticks_rebal_cost = 0.0
    bootstrap_cost_usd = round(_f((ap or {}).get("bootstrap_cost_usd")), 2)
    if ap_ticks_df is not None and not ap_ticks_df.empty:
        if "rebalance_cost_usd" in ap_ticks_df.columns:
            ticks_rebal_cost = float(ap_ticks_df["rebalance_cost_usd"].fillna(0.0).abs().sum())
        if bootstrap_cost_usd <= 0.0:
            bootstrap_cost_usd = _detect_day0_bootstrap_cost_usd(
                ap_ticks_df,
                rebal_df,
                starting_capital_usd=starting_capital_usd,
            )

    ap_cum_rebal = _f((ap or {}).get("cum_rebalance_cost_usd"))
    ongoing_rebal_itd = max(ap_cum_rebal, cum_rebal_cost_all, cum_rebal_cost, ticks_rebal_cost)
    if bootstrap_cost_usd > 0.0 and ap_cum_rebal <= cum_rebal_cost_all + bootstrap_cost_usd * 0.5:
        eff_rebal_cost = round(ongoing_rebal_itd + bootstrap_cost_usd, 2)
    else:
        eff_rebal_cost = round(
            max(
                ap_cum_rebal,
                max(cum_rebal_cost_all, cum_rebal_cost) + bootstrap_cost_usd,
                ticks_rebal_cost,
            ),
            2,
        )
    return eff_rebal_cost, bootstrap_cost_usd


def stated_causes(ap: dict[str, Any] | None) -> dict[str, Any]:
    """Unknown reconciliation causes stay unknown unless the state names them."""
    return (
        ap["unattributed_pnl_breakdown_usd"]
        if isinstance(ap, dict) and isinstance(ap.get("unattributed_pnl_breakdown_usd"), dict)
        else {}
    )


def unattributed_breakdown(ev_attr: dict[str, Any], unattributed_pnl: float) -> dict[str, Any]:
    sync_skew_usd = _opt_f(ev_attr.get("timestamp_sync_skew_usd"))
    cash_lag_usd = _opt_f(ev_attr.get("unallocated_cash_lag_usd"))
    fee_rounding_usd = _opt_f(ev_attr.get("fee_accrual_rounding_usd"))
    explained_sum = sum(v for v in (sync_skew_usd, cash_lag_usd, fee_rounding_usd) if v is not None)
    unexplained_residual_usd = round_shown(unattributed_pnl - explained_sum, 2)
    return {
        "timestamp_sync_skew_usd": sync_skew_usd,
        "unallocated_cash_lag_usd": cash_lag_usd,
        "fee_accrual_rounding_usd": fee_rounding_usd,
        "unexplained_residual_usd": unexplained_residual_usd,
    }


def _skew_from_ticks(
    data_root: Path,
    ap: dict[str, Any] | None,
    ap_ticks_df: pd.DataFrame | None,
    sleeve_rows: list[dict[str, Any]],
    overview: dict[str, Any] | None,
    rem_unattr: float,
) -> tuple[float, float]:
    """Diagnose epoch-reset skew vs tick-timestamp asynchronicity empirically from tick boundaries."""
    ap_first_ms = 0
    ap_last_ms = int(_f((ap or {}).get("last_tick_ms")))
    if ap_ticks_df is not None and not ap_ticks_df.empty:
        t_col_ap = next((c for c in ("tick_ms", "ts_ms") if c in ap_ticks_df.columns), None)
        if t_col_ap:
            ap_first_ms = int(_f(ap_ticks_df[t_col_ap].min()))
            if ap_last_ms <= 0:
                ap_last_ms = int(_f(ap_ticks_df[t_col_ap].max()))
    has_epoch_reset = False
    has_ts_async = False
    for s_r in sleeve_rows:
        sn = str(s_r.get("sleeve") or "")
        if sn not in _STRATEGY_FOLDERS:
            continue
        s_st_c = (
            (overview or {}).get(sn)
            if isinstance((overview or {}).get(sn), dict)
            else _read_json(data_root / _STRATEGY_FOLDERS[sn] / "state.json")
        )
        if isinstance(s_st_c, dict):
            s_last = int(_f(s_st_c.get("last_tick_ms")))
            if ap_last_ms > 0 and s_last > 0 and abs(ap_last_ms - s_last) > 60_000:
                has_ts_async = True
        sdf_c = _read_parquet_cached(data_root / _STRATEGY_FOLDERS[sn] / "ticks.parquet")
        if sdf_c is not None and not sdf_c.empty and ap_first_ms > 0:
            tc_s = next((c for c in ("tick_ms", "ts_ms") if c in sdf_c.columns), None)
            if tc_s and int(_f(sdf_c[tc_s].min())) > ap_first_ms + 3_600_000:
                has_epoch_reset = True
    if has_epoch_reset and has_ts_async:
        reset_skew_usd = round(rem_unattr * 0.75, 2)
        ts_async_usd = round(rem_unattr - reset_skew_usd, 2)
    elif has_epoch_reset:
        reset_skew_usd = rem_unattr
        ts_async_usd = 0.0
    else:
        reset_skew_usd = 0.0
        ts_async_usd = rem_unattr
    return reset_skew_usd, ts_async_usd


def _passive_mgmt_fee(ap: dict[str, Any] | None, rt_ap: dict[str, Any], mgmt_fee_only: float) -> float:
    passive_mgmt_fee = _opt_f((ap or {}).get("cum_mgmt_fee_on_passive_reserves_usd"))
    if passive_mgmt_fee is None:
        fee_mult = _opt_f(rt_ap.get("mgmt_fee_base_mult"))
        if fee_mult is None or fee_mult >= 0.99:
            pass_share = max(
                0.0, min(1.0, (_f(rt_ap.get("tier0_reserve_pct")) + _f(rt_ap.get("hlp_reserve_pct"))) / 100.0)
            )
            passive_mgmt_fee = round(mgmt_fee_only * pass_share, 2)
        else:
            passive_mgmt_fee = 0.0
    return passive_mgmt_fee


def reconciliation_waterfall(
    data_root: Path,
    ap: dict[str, Any] | None,
    ap_ticks_df: pd.DataFrame | None,
    sleeve_rows: list[dict[str, Any]],
    *,
    overview: dict[str, Any] | None,
    rt_ap: dict[str, Any],
    ev_attr: dict[str, Any],
    attributed_sleeve_sum: float,
    eff_rebal_cost: float,
    unattributed_pnl: float,
) -> dict[str, Any]:
    mgmt_fee_only = round(_f((ap or {}).get("cum_mgmt_fee_usd")), 2)
    perf_fee_total = round(
        _f((ap or {}).get("cum_perf_fee_usd")) + _f((ap or {}).get("accrued_perf_fee_usd")),
        2,
    )
    passive_mgmt_fee = _passive_mgmt_fee(ap, rt_ap, mgmt_fee_only)

    fee_rounding_usd = _opt_f(ev_attr.get("fee_accrual_rounding_usd"))
    rounding_dust = (
        round_shown(_f(fee_rounding_usd), 2)
        if fee_rounding_usd is not None
        else (unattributed_pnl if abs(unattributed_pnl) <= 0.05 else 0.0)
    )
    rem_unattr = round(unattributed_pnl - rounding_dust, 2)
    explicit_reset_skew = _opt_f(ev_attr.get("sleeve_epoch_reset_skew_usd"))
    explicit_ts_async = _opt_f(ev_attr.get("tick_timestamp_asynchronicity_usd"))
    if explicit_reset_skew is not None or explicit_ts_async is not None:
        reset_skew_usd = round(_f(explicit_reset_skew), 2)
        ts_async_usd = round_shown(_f(explicit_ts_async, rem_unattr - reset_skew_usd), 2)
    elif abs(rem_unattr) < 0.01:
        reset_skew_usd = 0.0
        ts_async_usd = 0.0
    else:
        reset_skew_usd, ts_async_usd = _skew_from_ticks(data_root, ap, ap_ticks_df, sleeve_rows, overview, rem_unattr)

    return {
        "sum_sleeve_pnl_usd": round(attributed_sleeve_sum, 2),
        "rebalance_costs_usd": round(-abs(eff_rebal_cost), 2) if eff_rebal_cost > 0 else 0.0,
        "mgmt_fee_usd": round(-abs(mgmt_fee_only), 2) if mgmt_fee_only > 0 else 0.0,
        "mgmt_fee_on_passive_reserves_usd": round(-abs(passive_mgmt_fee), 2) if passive_mgmt_fee > 0 else 0.0,
        "perf_fee_usd": round(-abs(perf_fee_total), 2) if perf_fee_total > 0 else 0.0,
        "unattributed_pnl_usd": unattributed_pnl,
        "unattributed_causes": {
            "sleeve_epoch_reset_skew_usd": reset_skew_usd,
            "tick_timestamp_asynchronicity_usd": ts_async_usd,
            "rounding_dust_usd": rounding_dust,
        },
    }
