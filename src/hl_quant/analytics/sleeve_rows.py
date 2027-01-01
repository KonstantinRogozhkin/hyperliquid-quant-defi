"""Per-leaderboard-row audits: idle cash & capital efficiency, P&L bridge, neutrality audit.

Extracted verbatim from ``hl_quant.hl_analytics_risk`` (now a re-export facade)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hl_quant.common.io import dict_or_empty
from hl_quant.common.parquet import read_parquet_cached as _read_parquet_cached
from hl_quant.common.num import as_float as _f
from hl_quant.domain.sleeve_pnl import IO_READ_ENGINES, read_cta_pnl, read_sleeve_pnl, sleeve_cost_magnitude_usd
from hl_quant.domain.strategy_registry import (
    DIRECTIONAL_OR_RV_ENGINES,
    EVENT_ALPHA_ENGINES,
    PAPER_SLEEVE_ENGINES,
    analytics_artifact_dirs,
    engine_of,
)
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.analytics._shared import (
    _read_json,
)
from hl_quant.analytics.performance import (
    _clean_zero,
)
from hl_quant.analytics.lookthrough import (
    extract_sleeve_cash_and_sweep,
)


def _compute_row_idle_cash_and_capital_eff(
    data_root: Path,
    rid: str,
    tier0_apr: float,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    folder_map = analytics_artifact_dirs(*PAPER_SLEEVE_ENGINES)
    folder = folder_map.get(rid)
    if not folder:
        return None, None
    st = _read_json(data_root / folder / "state.json")
    if not isinstance(st, dict):
        return None, None

    eq = max(0.0, _f(st.get("equity_usd")))
    positions = dict_or_empty(st.get("positions"))
    settlement_positions = (
        st["settlement_positions"]
        if rid == "micro_alpha_paper" and isinstance(st.get("settlement_positions"), dict)
        else {}
    )
    locked = max(0.0, _f(st.get("margin_locked_usd"), _f(st.get("collateral_used_usd"))))
    spot_locked = 0.0
    margin_locked = 0.0
    tot_ntl = 0.0
    weighted_apr = 0.0
    from hl_quant.hl_diagnostics_doctor import extract_position_nominal_apr

    for pos in [*positions.values(), *settlement_positions.values()]:
        if not isinstance(pos, dict):
            continue
        if rid == "micro_alpha_paper" and pos.get("status") == "resting_alo":
            continue
        s_l = max(0.0, _f(pos.get("spot_notional_usd")))
        m_l = max(
            0.0,
            _f(
                pos.get("margin_locked_usd"),
                _f(pos.get("perp_margin_usd"), _f(pos.get("collateral_posted_usd"), _f(pos.get("boros_margin_usd")))),
            ),
        )
        ntl = max(0.0, _f(pos.get("notional_usd") or pos.get("leg_notional_usd") or pos.get("perp_notional_usd") or s_l))
        apr = extract_position_nominal_apr(pos, prefer_ewma=True)
        if apr == 0.0 and pos.get("entry_funding_apr_pct") is not None:
            apr = abs(_f(pos.get("entry_funding_apr_pct")))
        spot_locked += s_l
        margin_locked += m_l
        tot_ntl += ntl
        weighted_apr += ntl * apr

    if locked <= 0.0:
        locked = spot_locked + margin_locked if (spot_locked + margin_locked) > 0.0 else tot_ntl

    cash_info = extract_sleeve_cash_and_sweep(st, eq=eq, locked=locked, tier0_apr=tier0_apr)
    idle_drag = {
        "uninvested_cash_usd": cash_info["uninvested_cash_usd"],
        "uninvested_cash_pct": cash_info["uninvested_cash_pct"],
        "deployed_usd": cash_info["deployed_usd"],
        "hlp_or_tier0_swept_usd": cash_info["hlp_or_tier0_swept_usd"],
        "foregone_tier0_yield_usd_per_day": cash_info["foregone_tier0_yield_usd_per_day"],
        "idle_cash_drag_usd_per_day": cash_info["idle_cash_drag_usd_per_day"],
        "reserve_sweep_enabled": cash_info["reserve_sweep_enabled"],
        "reserve_apr_pct": cash_info["reserve_apr_pct"],
        "reserve_yield_usd": cash_info["reserve_yield_usd"],
    }

    cap_eff: dict[str, Any] | None = None
    from hl_quant.hl_diagnostics_doctor import compute_capital_efficiency

    if tot_ntl > 0.0:
        nom_apr = weighted_apr / tot_ntl
        cap_eff = compute_capital_efficiency(
            notional_usd=tot_ntl,
            locked_spot_usd=spot_locked,
            locked_margin_usd=margin_locked,
            nominal_apr_pct=nom_apr,
            benchmark_tier0_apr_pct=tier0_apr,
        )
        cap_eff["reserve_swept_usd"] = cash_info["tier0_swept_usd"]
        cap_eff["reserve_apr_pct"] = cash_info["reserve_apr_pct"]
        cap_eff["reserve_yield_usd"] = cash_info["reserve_yield_usd"]
        cap_eff["reserve_sweep_enabled"] = cash_info["reserve_sweep_enabled"]
    elif cash_info["tier0_swept_usd"] > 0.0:
        swept_v = float(cash_info["tier0_swept_usd"])
        cap_eff = compute_capital_efficiency(
            notional_usd=swept_v,
            locked_spot_usd=0.0,
            locked_margin_usd=swept_v,
            nominal_apr_pct=float(cash_info["reserve_apr_pct"]),
            benchmark_tier0_apr_pct=tier0_apr,
        )
        cap_eff["reserve_swept_usd"] = cash_info["tier0_swept_usd"]
        cap_eff["reserve_apr_pct"] = cash_info["reserve_apr_pct"]
        cap_eff["reserve_yield_usd"] = cash_info["reserve_yield_usd"]
        cap_eff["reserve_sweep_enabled"] = cash_info["reserve_sweep_enabled"]
    return idle_drag, cap_eff



def _compute_row_pnl_bridge(
    data_root: Path,
    rid: str,
    row: dict[str, Any],
    *,
    tier0_apr: float,
    parquet_cache: dict[Path, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Compute Gross-to-Net P&L Waterfall Bridge & ``cost_to_gross_alpha_ratio`` for a leaderboard row."""
    folder_map = analytics_artifact_dirs(*PAPER_SLEEVE_ENGINES, "metamodel")
    gross_funding = 0.0
    gross_basis_mtm = 0.0
    idle_reserve_yield = 0.0
    fees_abs = 0.0
    slip_abs = 0.0
    net_total_pnl = 0.0

    mgmt_fee_abs = 0.0
    perf_fee_abs = 0.0
    rebal_cost = 0.0

    if rid == "autopilot":
        st = _read_json(portfolio_store(data_root).state) or {}
        sc = _f(st.get("starting_capital_usd"), 250_000.0)
        gross_eq = _f(st.get("gross_equity_usd"), _f(st.get("equity_usd"), sc))
        net_eq = _f(st.get("net_equity_usd"), gross_eq)
        rebal_cost = abs(_f(st.get("cum_rebalance_cost_usd")))
        mgmt_fee_abs = abs(_f(st.get("cum_mgmt_fee_usd")))
        perf_fee_abs = abs(_f(st.get("cum_perf_fee_usd"))) + abs(_f(st.get("accrued_perf_fee_usd")))
        mgmt_perf = mgmt_fee_abs + perf_fee_abs
        fees_abs = rebal_cost + mgmt_perf
        sleeve_cum_pnl = dict_or_empty(st.get("sleeve_cum_pnl_usd"))
        ys_yield = max(
            0.0,
            _f(st.get("cum_hyperevm_yield_stack_usd"), _f(sleeve_cum_pnl.get("hyperevm_yield_stack"))),
        )
        # ``cum_yield_collateral_usd`` and ``cum_margin_netting_recycle_usd`` are already in the P&L of the sleeves and
        # of Tier-0: adding them here once more would take them out of the funding remainder below.
        idle_reserve_yield = (
            max(0.0, _f(st.get("cum_tier0_lending_yield_usd")))
            + max(0.0, _f(st.get("cum_hlp_savings_yield_usd")))
            + ys_yield
        )
        cta_sleeve_pnl = sleeve_cum_pnl.get("crisis_cta")
        cta_pnl = (
            _f(cta_sleeve_pnl)
            if (cta_sleeve_pnl is not None and abs(_f(cta_sleeve_pnl)) > 1e-9)
            else read_cta_pnl(dict_or_empty(st.get("cta_state"))).net_usd
        )
        non_funding_mtm = cta_pnl
        for sl_k, sl_v in sleeve_cum_pnl.items():
            # Books that earn on price: their result must not land in the funding remainder below.
            if engine_of(str(sl_k or "")) in DIRECTIONAL_OR_RV_ENGINES | EVENT_ALPHA_ENGINES:
                non_funding_mtm += _f(sl_v)
        gross_basis_mtm = non_funding_mtm
        raw_gross_gain = (gross_eq - sc) + rebal_cost
        gross_funding = raw_gross_gain - idle_reserve_yield - gross_basis_mtm
        net_total_pnl = net_eq - sc
    elif rid == "crisis_cta":
        ap_st = _read_json(portfolio_store(data_root).state) or {}
        cta_ledger = read_cta_pnl(dict_or_empty(ap_st.get("cta_state")))
        gross_basis_mtm = cta_ledger.price_usd
        gross_funding = cta_ledger.funding_usd
        idle_reserve_yield = cta_ledger.collateral_yield_usd
        fees_abs = cta_ledger.fees_usd
        net_total_pnl = cta_ledger.net_usd
    elif engine_of(rid) == "nmr_hedge":
        from hl_quant.portfolio.nmr_hedge_desk import compute_nmr_hedge_pnl_bridge

        return compute_nmr_hedge_pnl_bridge(data_root, rid)
    elif rid == "testnet_alo_live":
        attr = _read_json(data_root / "hl_testnet_attribution" / "attribution.json") or {}
        gross_funding = _f(attr.get("funding_pnl_usd"))
        gross_basis_mtm = _f(attr.get("realized_price_pnl_usd")) + _f(attr.get("unrealized_price_pnl_usd"))
        fees_abs = abs(_f(attr.get("fees_usd")))
        net_total_pnl = _f(attr.get("net_attributed_pnl_usd"), gross_funding + gross_basis_mtm - fees_abs)
    elif rid == "mm_paper_queue":
        mm_doc = _read_json(data_root / "hl_mm_paper_queue" / "summary.json") or _read_json(data_root / "hl_mm_testnet" / "summary.json") or {}
        summaries = dict_or_empty(mm_doc.get("summaries"))
        for csum in summaries.values():
            if not isinstance(csum, dict):
                continue
            gross_funding += _f(csum.get("cum_spread_capture_usd")) + _f(csum.get("cum_funding_usd"))
            gross_basis_mtm += _f(csum.get("cum_adverse_selection_usd")) + _f(csum.get("cum_inventory_mtm_usd"))
            fees_abs += abs(_f(csum.get("cum_maker_fees_usd")))
            net_total_pnl += _f(csum.get("net_pnl_usd"))
    elif rid in folder_map:
        folder = folder_map[rid]
        st = _read_json(data_root / folder / "state.json") or {}
        eq = _f(st.get("equity_usd"), _f(row.get("equity_usd")))
        sc = _f(st.get("starting_capital_usd"))
        locked = max(0.0, _f(st.get("margin_locked_usd"), _f(st.get("collateral_used_usd"))))
        cash_info = extract_sleeve_cash_and_sweep(st, eq=eq, locked=locked, tier0_apr=tier0_apr)

        engine = engine_of(rid) or "carry"
        price_is_residual = False
        if engine in IO_READ_ENGINES:
            # metamodel: funding / costs are rebuilt from ticks.parquet when state.json lacks them.
            gross_funding = _f(st.get("cum_funding_usd"))
            ticks_df = _read_parquet_cached(data_root / folder / "ticks.parquet", parquet_cache)
            if gross_funding == 0.0 and ticks_df is not None and not ticks_df.empty and "fund_pnl_usd" in ticks_df.columns:
                gross_funding = float(pd.to_numeric(ticks_df["fund_pnl_usd"], errors="coerce").fillna(0.0).sum())
            if sc > 0.0:
                mm_costs = abs(_f(st.get("cum_costs_usd")))
                if mm_costs == 0.0 and ticks_df is not None and not ticks_df.empty and "cost_pnl_usd" in ticks_df.columns:
                    mm_costs = float(pd.to_numeric(ticks_df["cost_pnl_usd"], errors="coerce").fillna(0.0).abs().sum())
                gross_basis_mtm = (eq - sc) + mm_costs - gross_funding
        else:
            sleeve_pnl = read_sleeve_pnl(engine, st, equity_usd=eq, starting_capital_usd=sc)
            gross_funding = sleeve_pnl.funding_usd
            price_is_residual = sleeve_pnl.price_usd is None
            gross_basis_mtm = sleeve_pnl.price_usd or 0.0

        idle_reserve_yield = (
            max(0.0, _f(st.get("cum_hlp_yield_usd")))
            + max(0.0, _f(st.get("cum_collateral_yield_usd")))
            + max(0.0, float(cash_info.get("reserve_yield_usd") or 0.0))
        )

        total_costs_abs = sleeve_cost_magnitude_usd(engine, st)
        if engine in IO_READ_ENGINES and total_costs_abs == 0.0:
            ticks_df = _read_parquet_cached(data_root / folder / "ticks.parquet", parquet_cache)
            if ticks_df is not None and not ticks_df.empty and "cost_pnl_usd" in ticks_df.columns:
                total_costs_abs = float(pd.to_numeric(ticks_df["cost_pnl_usd"], errors="coerce").fillna(0.0).abs().sum())

        explicit_fee = _f(st.get("cum_fee_usd"), _f(st.get("cum_fees_usd"), -1.0))
        explicit_slip = _f(st.get("cum_slippage_usd"), -1.0)
        if explicit_fee >= 0.0 or explicit_slip >= 0.0:
            fees_abs = max(0.0, explicit_fee) if explicit_fee >= 0.0 else max(0.0, total_costs_abs - max(0.0, explicit_slip))
            slip_abs = max(0.0, explicit_slip) if explicit_slip >= 0.0 else max(0.0, total_costs_abs - fees_abs)
        else:
            # Check trades.parquet for explicit fee_usd / slippage_usd breakdown
            tr_df = _read_parquet_cached(data_root / folder / "trades.parquet", parquet_cache)
            tr_fee_sum = 0.0
            tr_slip_sum = 0.0
            if tr_df is not None and not tr_df.empty:
                if "fee_usd" in tr_df.columns:
                    tr_fee_sum += float(pd.to_numeric(tr_df["fee_usd"], errors="coerce").fillna(0.0).abs().sum())
                if "slippage_usd" in tr_df.columns:
                    tr_slip_sum += float(pd.to_numeric(tr_df["slippage_usd"], errors="coerce").fillna(0.0).abs().sum())
                if "exit_fee_usd" in tr_df.columns:
                    tr_fee_sum += float(pd.to_numeric(tr_df["exit_fee_usd"], errors="coerce").fillna(0.0).abs().sum())
                if "exit_slippage_usd" in tr_df.columns:
                    tr_slip_sum += float(pd.to_numeric(tr_df["exit_slippage_usd"], errors="coerce").fillna(0.0).abs().sum())
            if tr_slip_sum > 0.0:
                if tr_fee_sum + tr_slip_sum > 0.0 and total_costs_abs > 0.0:
                    scale_c = total_costs_abs / (tr_fee_sum + tr_slip_sum)
                    fees_abs = tr_fee_sum * scale_c
                    slip_abs = tr_slip_sum * scale_c
                else:
                    fees_abs = max(0.0, total_costs_abs - tr_slip_sum)
                    slip_abs = min(total_costs_abs, tr_slip_sum) if total_costs_abs > 0.0 else tr_slip_sum
            else:
                fees_abs = total_costs_abs
                slip_abs = 0.0

        total_costs_eff = fees_abs + slip_abs
        if price_is_residual and sc > 0.0:
            # The ledger publishes no price P&L key: derive it from equity after funding, idle yield and costs.
            gross_basis_mtm = (eq - sc) + total_costs_eff - gross_funding - idle_reserve_yield
        if sc > 0.0:
            net_total_pnl = eq - sc
        else:
            net_total_pnl = (gross_funding + gross_basis_mtm + idle_reserve_yield) - total_costs_eff

    total_gross_income = gross_funding + gross_basis_mtm + idle_reserve_yield
    total_costs_eff = fees_abs + slip_abs
    gross_alpha = gross_funding + gross_basis_mtm
    # Autopilot's execution costs bundle fund-level mgmt/perf fees (kept so gross + costs == net);
    # the cost-to-alpha ratio measures trading friction only, so it uses rebalance cost alone.
    ratio_costs = rebal_cost if rid == "autopilot" else total_costs_eff
    if ratio_costs <= 1e-9:
        cost_ratio: float | None = 0.0
    elif gross_alpha > 1e-4:
        cost_ratio = round(ratio_costs / gross_alpha, 2)
    else:
        cost_ratio = None

    out: dict[str, Any] = {
        "gross_funding_usd": round(gross_funding, 2),
        "gross_basis_or_pair_mtm_usd": round(gross_basis_mtm, 2),
        "idle_reserve_yield_usd": round(idle_reserve_yield, 2),
        "total_gross_income_usd": round(total_gross_income, 2),
        "entry_exit_fees_usd": _clean_zero(round(-fees_abs, 2)),
        "slippage_impact_usd": _clean_zero(round(-slip_abs, 2)),
        "total_execution_costs_usd": _clean_zero(round(-total_costs_eff, 2)),
        "net_total_pnl_usd": round(net_total_pnl, 2),
        "cost_to_gross_alpha_ratio": cost_ratio,
    }
    if rid == "autopilot":
        out["mgmt_fee_usd"] = _clean_zero(round(-mgmt_fee_abs, 2))
        out["perf_fee_usd"] = _clean_zero(round(-perf_fee_abs, 2))
        out["rebalance_cost_usd"] = _clean_zero(round(-rebal_cost, 2))
    return out


def _compute_row_neutrality_audit(
    data_root: Path,
    rid: str,
    row: dict[str, Any],
    *,
    btc_exposure: dict[str, Any] | None = None,
    net_exposure_pct: float | None = None,
    parquet_cache: dict[Path, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Compute honest market-neutrality audit (hedged structure, 24h peak directional USD/NAV%, BTC beta)."""
    folder_map = analytics_artifact_dirs(*PAPER_SLEEVE_ENGINES, "metamodel", "allocator")
    realized_beta: float | None = None
    if isinstance(btc_exposure, dict) and btc_exposure.get("beta") is not None:
        realized_beta = round(_f(btc_exposure.get("beta")), 4)

    eq = max(_f(row.get("equity_usd")), 0.0)
    is_hedged = rid not in {"crisis_cta", "mm_paper_queue"}
    max_dir_usd = 0.0
    max_dir_pct = 0.0

    if rid == "micro_alpha_paper":
        st = _read_json(data_root / "hl_micro_alpha_paper" / "state.json") or {}
        eq = max(eq, _f(st.get("equity_usd"), 25_000.0), 1.0)
        if realized_beta is None and st.get("ex_ante_beta_btc") is not None:
            realized_beta = round(_f(st.get("ex_ante_beta_btc")), 4)

        # Open naked directional notional
        open_unhedged_signed = 0.0
        open_unhedged_gross = 0.0
        any_unhedged = False
        for p in (st.get("positions") or {}).values() if isinstance(st.get("positions"), dict) else ():
            if isinstance(p, dict) and str(p.get("status") or "open").lower() != "resting_alo":
                ntl = abs(_f(p.get("notional_usd")))
                sgn = 1.0 if str(p.get("side") or "long").lower() == "long" else -1.0
                open_unhedged_signed += sgn * ntl
                open_unhedged_gross += ntl
                if ntl > 0.0:
                    any_unhedged = True
        for sp_p in (st.get("settlement_positions") or {}).values() if isinstance(st.get("settlement_positions"), dict) else ():
            if isinstance(sp_p, dict):
                ntl = abs(_f(sp_p.get("notional_usd")))
                sgn = 1.0 if str(sp_p.get("side") or "short").lower() == "long" else -1.0
                if bool(sp_p.get("beta_hedged", False)):
                    unh = abs(_f(sp_p.get("unhedged_beta_usd")))
                    open_unhedged_signed += sgn * unh
                    open_unhedged_gross += unh
                else:
                    open_unhedged_signed += sgn * ntl
                    open_unhedged_gross += ntl
                    if ntl > 0.0:
                        any_unhedged = True

        # Inspect 24h trades for unhedged naked directional legs (e.g. TRUMP / kPEPE)
        tr_df = _read_parquet_cached(data_root / "hl_micro_alpha_paper" / "trades.parquet", parquet_cache)
        peak_24h_unhedged = 0.0
        if tr_df is not None and not tr_df.empty and "action" in tr_df.columns:
            ts_col = next((c for c in ("ts_ms", "tick_ms") if c in tr_df.columns), None)
            ts_series = pd.to_numeric(tr_df[ts_col], errors="coerce") if ts_col else pd.Series(dtype=float)
            max_ts = int(ts_series.max()) if not ts_series.dropna().empty else 0
            cutoff_24h = max(0, max_ts - 86_400_000) if max_ts > 0 else 0
            by_tick_unhedged: dict[int, float] = {}
            for rec in tr_df.to_dict(orient="records"):
                act = str(rec.get("action") or "").upper()
                if act not in {"OPEN", "SETTLEMENT_OPEN", "FILL"}:
                    continue
                t_ms = int(_f(rec.get("ts_ms") or rec.get("tick_ms")))
                if cutoff_24h > 0 and t_ms > 0 and t_ms < cutoff_24h:
                    continue
                ntl = abs(_f(rec.get("notional_usd")))
                if ntl <= 0.0:
                    continue
                is_b_hedged = bool(rec.get("beta_hedged", False))
                if not is_b_hedged:
                    any_unhedged = True
                    bucket = t_ms // 60_000 if t_ms > 0 else 0
                    by_tick_unhedged[bucket] = by_tick_unhedged.get(bucket, 0.0) + ntl
                else:
                    unh_b = abs(_f(rec.get("avg_unhedged_beta_usd"), _f(rec.get("unhedged_beta_usd"), 0.0)))
                    if unh_b > 0.0:
                        bucket = t_ms // 60_000 if t_ms > 0 else 0
                        by_tick_unhedged[bucket] = by_tick_unhedged.get(bucket, 0.0) + unh_b
            if by_tick_unhedged:
                peak_24h_unhedged = max(by_tick_unhedged.values())

        state_unhedged = max(0.0, _f(st.get("avg_unhedged_beta_usd")))
        if state_unhedged > 0.0:
            any_unhedged = True
        max_dir_usd = max(abs(open_unhedged_signed), open_unhedged_gross, peak_24h_unhedged, state_unhedged)
        max_dir_pct = (max_dir_usd / eq) * 100.0 if eq > 0.0 else 0.0
        is_hedged = not any_unhedged
    elif rid == "crisis_cta":
        ap_st = _read_json(portfolio_store(data_root).state) or {}
        cta_st = dict_or_empty(ap_st.get("cta_state"))
        cta_w = dict_or_empty(cta_st.get("weights"))
        cta_alloc = max(eq, _f((ap_st.get("sleeve_allocations_usd") or {}).get("crisis_cta")), 0.0)
        net_w = abs(sum(_f(w) for w in cta_w.values()))
        max_dir_usd = cta_alloc * net_w
        max_dir_pct = net_w * 100.0
        is_hedged = False
    elif rid == "mm_paper_queue":
        mm_doc = _read_json(data_root / "hl_mm_paper_queue" / "summary.json") or _read_json(data_root / "hl_mm_testnet" / "summary.json") or {}
        summaries = dict_or_empty(mm_doc.get("summaries"))
        net_inv = abs(sum(_f(c.get("inventory_usd")) for c in summaries.values() if isinstance(c, dict)))
        eq = max(eq, _f(mm_doc.get("equity_usd"), _f(mm_doc.get("starting_capital_usd"), 10_000.0)), 1.0)
        max_dir_usd = net_inv
        max_dir_pct = (net_inv / eq) * 100.0 if eq > 0.0 else 0.0
        is_hedged = False
    elif engine_of(rid) == "nmr_hedge":
        from hl_quant.portfolio.nmr_hedge_desk import compute_nmr_hedge_exposure, read_nmr_hedge_state

        nmr_st = read_nmr_hedge_state(data_root, rid)
        _lev, net_pct = compute_nmr_hedge_exposure(nmr_st)
        eq = max(
            eq,
            _f(nmr_st.get("nmr_eq_usd"))
            + _f(dict_or_empty(nmr_st.get("bybit")).get("equity_usd"))
            + _f(dict_or_empty(nmr_st.get("hyperliquid")).get("equity_usd")),
            1.0,
        )
        max_dir_pct = abs(net_pct)
        max_dir_usd = eq * (max_dir_pct / 100.0)
        is_hedged = True
    elif rid == "testnet_alo_live":
        tn_risk = _read_json(data_root / "hl_testnet_risk" / "latest.json") or {}
        eq = max(eq, _f(tn_risk.get("equity_usd")), 1.0)
        from hl_quant.hl_diagnostics_doctor import extract_testnet_net_delta_pct

        nd_p = extract_testnet_net_delta_pct(tn_risk)
        if nd_p is not None:
            max_dir_pct = abs(nd_p)
        elif net_exposure_pct is not None:
            max_dir_pct = abs(float(net_exposure_pct))
        max_dir_usd = eq * (max_dir_pct / 100.0)
    else:
        folder = folder_map.get(rid)
        st = (_read_json(data_root / folder / "state.json") if folder else None) or {}
        rt = dict_or_empty(st.get("risk_telemetry"))
        if realized_beta is None:
            eb = st.get("ex_ante_beta_btc", st.get("net_btc_beta", rt.get("ex_ante_beta_btc")))
            if eb is not None and math.isfinite(_f(eb, float("nan"))):
                realized_beta = round(_f(eb), 4)
        eq = max(eq, _f(st.get("equity_usd"), _f(st.get("gross_equity_usd"), 0.0)))
        if net_exposure_pct is not None:
            cur_pct = abs(float(net_exposure_pct))
        elif st.get("net_delta_pct") is not None:
            cur_pct = abs(_f(st.get("net_delta_pct"), 0.0))
        elif rt.get("net_delta_pct") is not None or rt.get("net_directional_exposure_pct") is not None:
            cur_pct = abs(_f(rt.get("net_delta_pct"), _f(rt.get("net_directional_exposure_pct"), 0.0)))
        elif st.get("net_dollar_exposure_usd") is not None and eq > 0.0:
            cur_pct = abs(_f(st.get("net_dollar_exposure_usd"), 0.0) / eq * 100.0)
        elif rid == "listing_short_paper" and isinstance(st.get("positions"), dict) and eq > 0.0:
            ls_net_usd = sum(
                _f(p.get("btc_size")) * (_f(p.get("last_btc_px")) or _f(p.get("btc_entry_px")))
                - _f(p.get("size")) * (_f(p.get("last_mark_px")) or _f(p.get("entry_px")))
                for p in st["positions"].values()
                if isinstance(p, dict)
            )
            cur_pct = abs(ls_net_usd / eq * 100.0)
        else:
            cur_pct = 0.0
        peak_pct = cur_pct
        if folder:
            t_df = _read_parquet_cached(data_root / folder / "ticks.parquet", parquet_cache)
            if t_df is not None and not t_df.empty:
                nd_col = next((c for c in ("net_delta_pct", "net_exposure_pct", "net_directional_exposure_pct") if c in t_df.columns), None)
                ts_col = next((c for c in ("tick_ms", "ts_ms", "tick_hour_ms") if c in t_df.columns), None)
                sub = t_df
                if ts_col:
                    ts_v = pd.to_numeric(t_df[ts_col], errors="coerce")
                    if not ts_v.dropna().empty:
                        sub = t_df[ts_v >= float(ts_v.max()) - 86_400_000.0]
                if nd_col:
                    nd_vals = pd.to_numeric(sub[nd_col], errors="coerce").dropna().abs()
                    if not nd_vals.empty:
                        peak_pct = max(peak_pct, float(nd_vals.max()))
                elif "net_dollar_exposure_usd" in sub.columns and "equity_usd" in sub.columns:
                    nd_u = pd.to_numeric(sub["net_dollar_exposure_usd"], errors="coerce")
                    eq_s = pd.to_numeric(sub["equity_usd"], errors="coerce").replace(0.0, np.nan)
                    nd_vals = (nd_u / eq_s * 100.0).dropna().abs()
                    if not nd_vals.empty:
                        peak_pct = max(peak_pct, float(nd_vals.max()))
        max_dir_pct = peak_pct
        max_dir_usd = eq * (max_dir_pct / 100.0) if eq > 0.0 else 0.0

    return {
        "is_hedged_structure": bool(is_hedged),
        "max_net_directional_usd_24h": round(max_dir_usd, 2),
        "max_net_directional_pct_nav": round(max_dir_pct, 2),
        "realized_beta_btc": realized_beta,
    }
