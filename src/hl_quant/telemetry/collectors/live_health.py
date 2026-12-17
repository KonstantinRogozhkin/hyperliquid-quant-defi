"""RL ensemble, promoted alpha pool, fresh MM calibration, Autopilot idle capital and OrderLedger size gauges."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hl_quant.common.io import dict_or_empty
from hl_quant.telemetry.core import _num, _read_optional_json
from hl_quant.common.portfolio_store import portfolio_store


def _current_fund_watch(watch: dict[str, Any], state: Any, now_ms: int) -> bool:
    """Match the Live Desk window. Never present the previous book as the current one."""
    if not isinstance(state, dict) or state.get("nav_guard_pending_ms"):
        return False
    ts = _num(watch.get("ts_ms")) or 0
    tick = _num(state.get("last_tick_ms")) or 0
    budget = watch["budget"]
    return (
        0 < tick < ts and tick == _num(watch.get("base_tick_ms"))
        and 0 <= now_ms - ts < 300_000
        and ts // 86_400_000 == now_ms // 86_400_000 == _num(budget.get("day_utc"))
        and budget.get("mode") in ("normal", "freeze", "defensive")
        and _num(budget.get("daily_pnl_usd")) is not None
        and _num(watch.get("estimated_net_usd")) is not None
    )


AUTOPILOT_WATCH_METRIC_FAMILIES: frozenset[str] = frozenset(
    {
        "hl_autopilot_watch_timestamp_seconds",
        "hl_autopilot_watch_has_mids",
        "hl_autopilot_watch_quotes_received",
        "hl_autopilot_watch_quotes_required",
        "hl_autopilot_daily_pnl_estimate_usd",
        "hl_autopilot_loss_mode",
    }
)


def emit_autopilot_watch_metrics(
    b: Any,
    root: Path,
    *,
    now_utc: datetime | None = None,
    ap_doc: Any = None,
) -> None:
    """Emit the paper fund risk-watch gauges (``AUTOPILOT_WATCH_METRIC_FAMILIES``).

    The worker's risk watcher rewrites ``risk_watch.json`` about once a minute, apart from any
    scheduled job, so ``/metrics`` re-renders these families on every scrape.
    """
    if ap_doc is None:
        ap_doc = _read_optional_json(portfolio_store(root).state)
    watch = _read_optional_json(portfolio_store(root).risk_watch)
    if isinstance(watch, dict) and isinstance(watch.get("budget"), dict):
        b.emit("hl_autopilot_watch_timestamp_seconds", float(_num(watch.get("ts_ms")) or 0.0) / 1000,
               help_text="Last paper fund risk check in Unix seconds")
        now_ms = int((now_utc or datetime.now(tz=timezone.utc)).timestamp() * 1000)
        if _current_fund_watch(watch, ap_doc, now_ms):
            b.emit("hl_autopilot_watch_has_mids", int(bool(watch.get("has_mids"))),
                   help_text="Fresh HyperCore marks available at the last paper fund risk check")
            for field in ("quotes_received", "quotes_required"):
                if field in watch:
                    b.emit(f"hl_autopilot_watch_{field}", _num(watch[field]),
                           help_text=f"Unique price symbols for funded XS and CTA positions ({field})")
            b.emit("hl_autopilot_daily_pnl_estimate_usd", watch["budget"].get("daily_pnl_usd"),
                   help_text="Estimated fund PnL since the last UTC close in USD")
            b.emit("hl_autopilot_loss_mode", {"normal": 0, "freeze": 1, "defensive": 2}.get(watch["budget"].get("mode")),
                   help_text="Paper loss protection mode (0 normal, 1 frozen, 2 defensive)")


def _emit_live_health_and_rl_metrics(
    b: Any,
    *,
    data_root: Path | str | None = None,
    now_utc: datetime | None = None,
) -> None:
    """Emit read-only gauges for RL ensemble status, fresh MM calibration, idle capital, and ledger size."""
    root = Path(data_root) if data_root is not None else None
    rl_components = 0.0
    rl_netting_pct = 0.0
    rl_coins_active = 0.0
    promoted_total = 0.0
    promoted_active = 0.0
    promoted_quarantined = 0.0
    promoted_netting_pct = 0.0
    promoted_grad_stage = 0.0
    promoted_grad_cap_pct = 0.0
    mm_fresh_cal = 0.0
    ap_idle_weight = 0.0
    ledger_mb = 0.0

    if root is not None:
        xs_doc = _read_optional_json(root / "hl_xsec_alpha_paper" / "state.json")
        if isinstance(xs_doc, dict):
            xs_meta = xs_doc.get("last_signal_meta")
            if not isinstance(xs_meta, dict):
                xs_meta = dict_or_empty(xs_doc.get("last_meta"))
            rl_components = float(_num(xs_meta.get("rl_ensemble_active_components")) or 0.0)
            rl_netting_pct = float(_num(xs_meta.get("rl_ensemble_internal_netting_pct")) or 0.0)
            xs_pos = xs_doc.get("positions")
            if isinstance(xs_pos, dict):
                rl_coins_active = float(len(xs_pos))

        mm_uni = _read_optional_json(root / "hl_mm_universe.json")
        if isinstance(mm_uni, dict) and isinstance(mm_uni.get("fresh_calibrated_coins"), list):
            mm_fresh_cal = float(len(mm_uni["fresh_calibrated_coins"]))

        from hl_quant.hl_promoted_alpha_pool import build_promoted_alphas_view

        pool_doc = build_promoted_alphas_view(root)
        if isinstance(pool_doc, dict):
            promoted_total = float(_num(pool_doc.get("total_models")) or 0.0)
            promoted_active = float(_num(pool_doc.get("active_models")) or 0.0)
            promoted_quarantined = float(_num(pool_doc.get("quarantined_models")) or 0.0)
            promoted_netting_pct = float(_num(pool_doc.get("internal_netting_pct")) or 0.0)
            grad_doc = dict_or_empty(pool_doc.get("graduation"))
            promoted_grad_stage = float(_num(grad_doc.get("stage_code")) or 0.0)
            promoted_grad_cap_pct = float(_num(grad_doc.get("cap_weight_pct")) or 0.0)

        ap_doc = _read_optional_json(portfolio_store(root).state)
        emit_autopilot_watch_metrics(b, root, now_utc=now_utc, ap_doc=ap_doc)
        if isinstance(ap_doc, dict):
            act_w = dict_or_empty(ap_doc.get("actual_weights"))
            dep_f = dict_or_empty(ap_doc.get("last_sleeve_deployed_fracs"))
            reserve_keys = {"tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta"}
            for s_key, w_val in act_w.items():
                if str(s_key) in reserve_keys:
                    continue
                w_num = float(_num(w_val) or 0.0)
                if w_num <= 0.0:
                    continue
                d_num = float(_num(dep_f.get(s_key)) or 0.0)
                if d_num <= 1e-6:
                    ap_idle_weight += w_num

        for ledger_name in ("order_ledger.sqlite3", "ledger.sqlite3"):
            ledger_path = root / "hl_order_ledger" / ledger_name
            try:
                if ledger_path.is_file():
                    ledger_mb = round(ledger_path.stat().st_size / 1_000_000.0, 4)
                    break
            except OSError:
                ledger_mb = 0.0

    b.emit(
        "hl_rl_ensemble_active_components",
        rl_components,
        help_text="Number of active orthogonal RL alpha components in xsec_alpha_paper (target 4)",
    )
    b.emit(
        "hl_rl_ensemble_internal_netting_pct",
        rl_netting_pct,
        help_text="Internal cross-component netting efficiency (%) inside the 4-champion RL alpha ensemble",
    )
    b.emit(
        "hl_rl_ensemble_coins_active",
        rl_coins_active,
        help_text="Number of active coin positions held by the RL alpha ensemble sleeve",
    )
    b.emit(
        "hl_promoted_alpha_pool_models_count",
        promoted_total,
        help_text="Total verified participant neutral alpha models registered in the promoted alpha pool",
    )
    b.emit(
        "hl_promoted_alpha_pool_active_models",
        promoted_active,
        help_text="Number of active non-quarantined promoted alpha models contributing live signals",
    )
    b.emit(
        "hl_promoted_alpha_pool_quarantined_models",
        promoted_quarantined,
        help_text="Number of promoted alpha models currently quarantined by live drawdown/Sharpe/beta guards",
    )
    b.emit(
        "hl_promoted_alpha_pool_internal_netting_pct",
        promoted_netting_pct,
        help_text="Internal cross-model netting efficiency (%) inside the promoted neutral alpha pool",
    )
    b.emit(
        "hl_promoted_alpha_pool_graduation_stage",
        promoted_grad_stage,
        help_text="Autopilot graduation stage of promoted_alpha_pool_paper (0=shadow, 1=sandbox, 2=core)",
    )
    b.emit(
        "hl_promoted_alpha_pool_autopilot_cap_pct",
        promoted_grad_cap_pct,
        help_text="Effective Autopilot capital allocation cap (%) unlocked for promoted_alpha_pool_paper",
    )
    b.emit(
        "hl_mm_fresh_calibrated_coins",
        mm_fresh_cal,
        help_text="Count of freshly calibrated non-toxic MM coins in hl_mm_universe.json",
    )
    b.emit(
        "hl_autopilot_idle_capital_weight",
        round(ap_idle_weight, 6),
        help_text="Fraction of Autopilot NAV sitting in trading sleeves with zero active deployment",
    )
    b.emit(
        "hl_order_ledger_db_size_mb",
        ledger_mb,
        help_text="Current SQLite OrderLedger database file size in megabytes",
    )
