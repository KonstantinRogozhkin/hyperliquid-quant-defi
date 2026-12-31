"""``/api/v1/autopilot/attribution`` payload builder.

The parts live in :mod:`hl_quant.diagnostics.telemetry.attribution_report`; the P&L reconstruction of old states
(``legacy_attribution``) is re-exported here."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hl_quant.common.num import round_shown
from hl_quant.common.parquet import read_parquet_cached as _read_parquet_cached
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.diagnostics.standards import (
    resolve_deploy_epoch,
    resolve_tier0_benchmark_apr,
    resolve_window_cutoff_ms,
)
from hl_quant.diagnostics.telemetry._shared import _f, _read_json
from hl_quant.diagnostics.telemetry.attribution_report.cash import idle_cash_by_sleeve, netting_diagnostics
from hl_quant.diagnostics.telemetry.attribution_report.constraints import active_weight_constraints
from hl_quant.diagnostics.telemetry.attribution_report.moves import sleeve_moves
from hl_quant.diagnostics.telemetry.attribution_report.rebalances import merge_state_reasons, read_rebalance_journal
from hl_quant.diagnostics.telemetry.attribution_report.sleeves import (
    backfill_missing_pnl,
    build_sleeve_rows,
    settle_sleeve_rows,
    state_sleeve_pnl,
)
from hl_quant.diagnostics.telemetry.attribution_report.waterfall import (
    fund_totals,
    rebalance_cost_itd,
    reconciliation_waterfall,
    stated_causes,
    unattributed_breakdown,
)
from hl_quant.diagnostics.telemetry.attribution_report.window import WindowResult, window_result
from hl_quant.diagnostics.telemetry.legacy_attribution import (
    LEGACY_PRE_SCHEMA_SLEEVE_KEY as LEGACY_PRE_SCHEMA_SLEEVE_KEY,
    LEGACY_PRE_SCHEMA_SLEEVE_LABEL as LEGACY_PRE_SCHEMA_SLEEVE_LABEL,
    _parse_weight_json as _parse_weight_json,
    _reconstruct_historical_sleeve_pnl as _reconstruct_historical_sleeve_pnl,
    _reconstruct_legacy_null_weight_attribution as _reconstruct_legacy_null_weight_attribution,
)
from hl_quant.diagnostics.telemetry.lookthrough import _compute_lookthrough_metrics
from hl_quant.hl_portfolio_dashboard import normalize_autopilot_state


def build_autopilot_attribution_payload(
    data_root: Path,
    *,
    overview: dict[str, Any] | None = None,
    analytics: dict[str, Any] | None = None,
    window: str = "itd",
    now_ms: int | None = None,
    build_sha: str | None = None,
    built_at: str | None = None,
    epoch_id: str | None = None,
) -> dict[str, Any]:
    """Build ``GET /api/v1/autopilot/attribution`` payload."""
    deploy_epoch = resolve_deploy_epoch(data_root, build_sha=build_sha, built_at=built_at, epoch_id=epoch_id)
    norm_window, cutoff_ms = resolve_window_cutoff_ms(window, now_ms=now_ms, deploy_epoch=deploy_epoch)
    tier0_apr = resolve_tier0_benchmark_apr(data_root, overview=overview)

    ap_raw = (
        (overview or {})["autopilot"]
        if isinstance((overview or {}).get("autopilot"), dict)
        else _read_json(portfolio_store(data_root).state)
    )
    ap = normalize_autopilot_state(ap_raw, ticks_path=portfolio_store(data_root).ticks)
    lookthrough = _compute_lookthrough_metrics(data_root, ap_st=ap, overview=overview, analytics=analytics)

    sleeve_pnl_itd = state_sleeve_pnl(ap)
    ap_ticks_df = _read_parquet_cached(portfolio_store(data_root).ticks)
    rebal_df = _read_parquet_cached(portfolio_store(data_root).rebalances)
    backfill_missing_pnl(data_root, ap, rebal_df, sleeve_pnl_itd)
    sleeve_rows, residual_dust_sleeves = build_sleeve_rows(ap, sleeve_pnl_itd)

    cum_turnover_usd = _f((ap or {}).get("cum_turnover_usd"))
    journal = read_rebalance_journal(
        ap,
        ap_ticks_df,
        rebal_df,
        now_ms=now_ms,
        cutoff_ms=cutoff_ms,
        residual_dust_sleeves=residual_dust_sleeves,
    )
    cum_turnover_usd = max(cum_turnover_usd, journal.turnover_usd)
    merge_state_reasons(journal.reasons, ap, cutoff_ms=cutoff_ms)
    max_nav_move_24h_pct, corr_matrix, corr_shrinkage_delta = sleeve_moves(data_root, ap)

    fund = fund_totals(ap)
    eff_rebal_cost, bootstrap_cost_usd = rebalance_cost_itd(
        ap, ap_ticks_df, rebal_df, journal, starting_capital_usd=fund.starting_capital_usd
    )
    attributed_sleeve_sum, unattributed_pnl = settle_sleeve_rows(
        data_root,
        ap,
        rebal_df,
        sleeve_rows,
        master_net_pnl=fund.net_pnl_usd,
        eff_rebal_cost=eff_rebal_cost,
        cum_fees_usd=fund.fees_usd,
    )

    ev_attr = stated_causes(ap)
    unattributed_parts = unattributed_breakdown(ev_attr, unattributed_pnl)
    rt_ap = (ap or {})["risk_telemetry"] if isinstance((ap or {}).get("risk_telemetry"), dict) else {}
    reconciliation = reconciliation_waterfall(
        data_root,
        ap,
        ap_ticks_df,
        sleeve_rows,
        overview=overview,
        rt_ap=rt_ap,
        ev_attr=ev_attr,
        attributed_sleeve_sum=attributed_sleeve_sum,
        eff_rebal_cost=eff_rebal_cost,
        unattributed_pnl=unattributed_pnl,
    )
    weight_constraints_active = active_weight_constraints(ap, sleeve_rows, rt_ap)
    netting = netting_diagnostics(data_root)

    idle_by_sleeve = idle_cash_by_sleeve(data_root, ap, sleeve_rows, overview=overview, tier0_apr=tier0_apr)
    total_idle_usd = round(sum(idle_by_sleeve.values()), 2)
    lt_idle_pct = (
        round((total_idle_usd / fund.equity_usd) * 100.0, 2)
        if fund.equity_usd > 0.0
        else _f(lookthrough.get("lookthrough_idle_cash_pct"))
    )
    if isinstance(lookthrough, dict) and isinstance(ap, dict) and fund.equity_usd > 0.0:
        lookthrough["lookthrough_idle_cash_pct"] = lt_idle_pct
    foregone_daily = round_shown(total_idle_usd * (tier0_apr / 100.0) / 365.0, 4)

    # Windowed P&L, turnover & rebalance cost (preserving ITD totals for backward compatibility)
    if cutoff_ms <= 0:
        # Rebalances only, as in the shorter windows; ``cum_turnover_usd`` also holds the overlay's turnover.
        turnover_itd = journal.turnover_usd if journal.turnover_usd > 0.0 else cum_turnover_usd
        win = WindowResult(fund.net_pnl_usd, round(turnover_itd, 2), eff_rebal_cost, reconciliation)
    else:
        win = window_result(
            data_root,
            ap_raw,
            ap_ticks_df,
            rebal_df,
            sleeve_rows,
            journal,
            norm_window=norm_window,
            cutoff_ms=cutoff_ms,
            rt_ap=rt_ap,
            reconciliation=reconciliation,
        )

    return {
        "window": norm_window,
        "deploy_epoch": deploy_epoch,
        "master_net_pnl_itd_usd": fund.net_pnl_usd,
        "window_pnl_usd": win.pnl_usd,
        "window_turnover_usd": win.turnover_usd,
        "window_rebalance_cost_usd": win.rebalance_cost_usd,
        "cum_rebalance_cost_usd": eff_rebal_cost,
        "bootstrap_cost_usd": bootstrap_cost_usd,
        "ongoing_rebalance_cost_usd": round(max(0.0, eff_rebal_cost - bootstrap_cost_usd), 2),
        "cum_fees_usd": fund.fees_usd,
        "unattributed_pnl_usd": unattributed_pnl,
        "unattributed_pnl_breakdown_usd": unattributed_parts,
        "reconciliation": win.reconciliation,
        "weight_constraints_active": weight_constraints_active,
        "cum_turnover_usd": round(cum_turnover_usd, 2),
        "target_jump_turnover_24h_pct": (
            round(journal.target_jump_24h_pct, 2) if journal.target_jump_24h_pct is not None else None
        ),
        "max_sleeve_nav_move_24h_pct": round(max_nav_move_24h_pct, 4),
        "rebalance_reasons": journal.reasons,
        "residual_dust_sleeves": residual_dust_sleeves,
        "sleeves": sleeve_rows,
        "rebalances": journal.rows[-100:],
        "netting_diagnostics": netting,
        "lookthrough": lookthrough,
        "lookthrough_idle_cash": {
            "total_idle_cash_usd": total_idle_usd,
            "total_idle_cash_pct": lt_idle_pct,
            "by_sleeve_usd": idle_by_sleeve,
            "benchmark_tier0_apr_pct": tier0_apr,
            "foregone_tier0_yield_usd_per_day": foregone_daily,
        },
        "correlation_matrix": corr_matrix,
        "correlation_shrinkage_delta": corr_shrinkage_delta,
    }
