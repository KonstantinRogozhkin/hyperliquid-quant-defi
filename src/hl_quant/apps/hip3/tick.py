"""One idempotent HIP-3 cross-builder paper tick: markets -> MTM -> NAV guard -> exits -> scan -> entries -> settle."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import httpx

from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import cross_dex_scanner as cds
from hl_quant.alpha.carry import entry_gates as eg
from hl_quant.apps.hip3.config import Hip3PaperConfig
from hl_quant.apps.hip3.context import Hip3Tick
from hl_quant.apps.hip3.entries import allocate_pairs
from hl_quant.apps.hip3.exits import evaluate_exits
from hl_quant.apps.hip3.pricing import _pair_gross_notional_usd
from hl_quant.apps.hip3.scan import scan_candidates
from hl_quant.apps.hip3.settlement import settle_tick
from hl_quant.apps.hip3.state import _load_or_init_state, _resolve_hip3_data_root, _soft_persistence_env_enabled
from hl_quant.apps.hip3.valuation import apply_nav_guard, mark_positions
from hl_quant.common.http import make_client
from hl_quant.common.num import as_float, as_int
from hl_quant.autopilot.reserve_yield import accrue_idle_cash_reserve_yield
from hl_quant.data.finzdata_feed import load_finzdata_snapshot
from hl_quant.data.uw_feed import load_uw_snapshot
from hl_quant.storage.paper_ledger import serialized_tick


# Module-level default (one frozen instance, as the former inline default argument).
_DEFAULT_CONFIG = Hip3PaperConfig()


@serialized_tick
def _attach_external_snapshots(tk: Hip3Tick, data_root: Path, cfg: Hip3PaperConfig, ts_ms: int) -> None:
    if cfg.enable_uw_earnings_blackout or cfg.enable_uw_borrow_filter:
        tk.uw_snapshot = load_uw_snapshot(data_root, now_ms=ts_ms, max_age_hours=cfg.uw_snapshot_max_age_hours)
    if cfg.enable_finzdata_short_squeeze_guard:
        tk.finzdata_snapshot = load_finzdata_snapshot(data_root)


def run_hip3_paper_tick(
    client: httpx.Client | None = None,
    *,
    state_dir: Path,
    cfg: Hip3PaperConfig = _DEFAULT_CONFIG,
    now_ms: int | None = None,
    markets: list[hip3.Hip3BuilderMarket] | None = None,
    book_fetcher: Any = None,
    frontier_summary_path: Path | None = None,
    exit_only: bool = False,
    net_entry_guard: bool = False,
    info_url: str = hip3.HL_INFO_URL,
    enable_soft_persistence_entry: bool | None = None,
    soft_persistence_starter_scale: float | None = None,
    soft_persistence_hurdle_mult: float | None = None,
) -> dict[str, Any]:
    soft_persist = eg.resolve_soft_persistence(
        enable_override=enable_soft_persistence_entry,
        scale_override=soft_persistence_starter_scale,
        hurdle_mult_override=soft_persistence_hurdle_mult,
        cfg_enabled=cfg.enable_soft_persistence_entry,
        cfg_scale=cfg.soft_persistence_starter_scale,
        cfg_hurdle_mult=cfg.soft_persistence_hurdle_mult,
        env_enabled=_soft_persistence_env_enabled,
    )
    eff_soft_persist_enabled = soft_persist.enabled
    eff_soft_persist_scale = soft_persist.starter_scale
    eff_soft_persist_hurdle_mult = soft_persist.hurdle_mult
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    ny_session = hip3.classify_ny_tradfi_session(ts_ms)
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
    state = _load_or_init_state(state_path, cfg)

    prev_ms = as_int(state.get("last_tick_ms"), 0)
    prev_risk_ms = as_int(state.get("last_risk_check_ms"), 0)
    last_clamped_ms = as_int(state.get("last_clamped_ms"), 0)
    if exit_only:
        same_prev_hour = prev_risk_ms > 0 and (ts_ms <= prev_risk_ms or (ts_ms - prev_risk_ms) < 600_000)
        same_clamped_hour = (
            bool(state.get("nav_guard_pending_ms"))
            and last_clamped_ms > 0
            and (ts_ms <= last_clamped_ms or (ts_ms - last_clamped_ms) < 600_000)
        )
    elif int(cfg.min_tick_interval_ms) > 0:
        min_iv = int(cfg.min_tick_interval_ms)
        same_prev_hour = prev_ms > 0 and (ts_ms <= prev_ms or (ts_ms - prev_ms) < min_iv)
        same_clamped_hour = (
            bool(state.get("nav_guard_pending_ms"))
            and last_clamped_ms > 0
            and (ts_ms <= last_clamped_ms or (ts_ms - last_clamped_ms) < min_iv)
        )
    else:
        same_prev_hour = prev_ms > 0 and (ts_ms // 3_600_000) <= (prev_ms // 3_600_000)
        same_clamped_hour = (
            bool(state.get("nav_guard_pending_ms"))
            and last_clamped_ms > 0
            and (ts_ms // 3_600_000) <= (last_clamped_ms // 3_600_000)
        )
    if same_prev_hour or same_clamped_hour:
        pos_snap = state.get("positions") or {}
        gross_snap = round(sum(_pair_gross_notional_usd(p) for p in pos_snap.values()), 2)
        eq_snap = max(as_float(state.get("equity_usd"), cfg.starting_capital_usd), 1.0)
        return {
            "status": "duplicate_hour_skipped",
            "tick": {
                "ts_ms": ts_ms,
                "ny_session": ny_session,
                "dt_hours": 0.0,
                "equity_usd": state["equity_usd"],
                "liquidation_equity_usd": state.get("liquidation_equity_usd", state["equity_usd"]),
                "active_pairs": len(pos_snap),
                "gross_notional_usd": gross_snap,
                "gross_leverage": round(gross_snap / eq_snap, 3),
                "margin_locked_usd": state.get("margin_locked_usd", 0.0),
                "margin_utilization_pct": state.get("margin_utilization_pct", 0.0),
                "net_delta_usd": state.get("net_delta_usd", 0.0),
                "tick_funding_usd": 0.0,
                "tick_basis_mtm_usd": 0.0,
                "tick_costs_usd": 0.0,
                "tick_net_pnl_usd": 0.0,
                "opened_count": 0,
                "closed_count": 0,
                "nav_guard_triggered": bool(state.get("nav_guard_triggered", False)),
            },
            "state": state,
            "trades": [],
            "gated_stats": {},
            "markets_scanned": 0,
            "opps_evaluated": 0,
        }

    own_client = client is None and (markets is None or book_fetcher is None)
    http_client = client or (make_client(timeout=20.0, retries=2) if own_client else None)
    try:
        from hl_quant.hl_mm_avellaneda_stoikov import compute_passive_execution_quote

        if markets is None:
            assert http_client is not None
            _, live_markets = hip3.fetch_hip3_builders_and_markets(http_client, info_url=info_url, min_day_vol_usd=0.0)
            has_legacy_lighter_pos = any(
                isinstance(p, dict)
                and (
                    str(p.get("short_symbol") or "").startswith("lighter:")
                    or str(p.get("long_symbol") or "").startswith("lighter:")
                )
                for p in (state.get("positions") or {}).values()
            )
            has_legacy_variational_pos = any(
                isinstance(p, dict)
                and (
                    str(p.get("short_symbol") or "").startswith("variational:")
                    or str(p.get("long_symbol") or "").startswith("variational:")
                )
                for p in (state.get("positions") or {}).values()
            )
            if (cfg.enable_lighter_rwa or has_legacy_lighter_pos) and live_markets:
                hip3_bases = {m.base_symbol for m in live_markets}
                try:
                    lt_rwa_mkts = hip3.fetch_lighter_rwa_as_hip3_markets(
                        http_client, hip3_bases=hip3_bases, min_day_vol_usd=0.0
                    )
                    live_markets = [*live_markets, *lt_rwa_mkts]
                except Exception:
                    if cfg.enable_lighter_rwa:
                        raise
            if (cfg.enable_variational_rwa or has_legacy_variational_pos) and live_markets:
                hip3_bases = {m.base_symbol for m in live_markets if m.dex not in ("lighter", "variational")}
                try:
                    var_rwa_mkts = hip3.fetch_variational_rwa_as_hip3_markets(
                        http_client, hip3_bases=hip3_bases, min_day_vol_usd=0.0
                    )
                    live_markets = [*live_markets, *var_rwa_mkts]
                except Exception:
                    pass
        else:
            live_markets = list(markets)

        def _default_book(sym: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
            assert http_client is not None
            if sym.startswith("lighter:"):
                return cds.fetch_dex_l2_book(http_client, "lighter", sym.split(":", 1)[1], info_url=info_url)
            if sym.startswith("variational:"):
                return cds.fetch_dex_l2_book(http_client, "variational", sym.split(":", 1)[1], info_url=info_url)
            return cds.fetch_dex_l2_book(http_client, "hyperliquid", sym, info_url=info_url)

        get_book = book_fetcher or _default_book

        by_symbol: dict[str, hip3.Hip3BuilderMarket] = {m.full_symbol: m for m in live_markets}

        dt_cap_h = 168.0 if state.get("nav_guard_pending_ms") else 24.0
        dt_hours = max(0.0, min(dt_cap_h, (ts_ms - prev_ms) / 3_600_000.0)) if prev_ms > 0 else 0.0

        positions: dict[str, dict[str, Any]] = state.get("positions") or {}
        positions_backup = {k: dict(v) for k, v in positions.items()}
        prev_equity_start = as_float(state.get("equity_usd"), cfg.starting_capital_usd)
        locked_margin_start = sum(as_float(p.get("margin_locked_usd"), 0.0) for p in positions.values())
        prev_swept = as_float(state.get("swept_treasury_usd"), as_float(state.get("swept_to_treasury_usd"), 0.0))
        eff_hip3_data_root = _resolve_hip3_data_root(state_dir)
        idle_accrual = accrue_idle_cash_reserve_yield(
            state,
            now_ms=ts_ms,
            locked_capital_usd=locked_margin_start,
            equity_usd=prev_equity_start,
            reserve_apr_pct=cfg.idle_cash_lending_apr_pct,
            data_root=eff_hip3_data_root,
            has_open_positions=bool(positions),
            margin_buffer_share=cfg.margin_buffer_share,
            dt_cap_hours=dt_cap_h,
            prev_tick_ms=prev_ms,
            enabled=True,
        )
        last_idle_ms = int(idle_accrual["last_idle_accrual_ms"])
        eff_idle_apr_pct = float(idle_accrual["reserve_apr_pct"])
        tick_idle_yield_usd = float(idle_accrual["tick_reserve_yield_usd"])
        tick_funding_usd = 0.0
        tick_basis_mtm_usd = 0.0
        tick_costs_usd = 0.0
        trade_rows: list[dict[str, Any]] = []

        tk = Hip3Tick(
            by_symbol=by_symbol,
            cfg=cfg,
            compute_passive_execution_quote=compute_passive_execution_quote,
            dt_cap_h=dt_cap_h,
            dt_hours=dt_hours,
            eff_hip3_data_root=eff_hip3_data_root,
            eff_idle_apr_pct=eff_idle_apr_pct,
            eff_soft_persist_enabled=eff_soft_persist_enabled,
            eff_soft_persist_hurdle_mult=eff_soft_persist_hurdle_mult,
            eff_soft_persist_scale=eff_soft_persist_scale,
            enable_soft_persistence_entry=enable_soft_persistence_entry,
            exit_only=exit_only,
            frontier_summary_path=frontier_summary_path,
            get_book=get_book,
            http_client=http_client,
            info_url=info_url,
            last_idle_ms=last_idle_ms,
            live_markets=live_markets,
            markets=markets,
            net_entry_guard=net_entry_guard,
            ny_session=ny_session,
            own_client=own_client,
            positions=positions,
            positions_backup=positions_backup,
            prev_ms=prev_ms,
            prev_risk_ms=prev_risk_ms,
            prev_swept=prev_swept,
            state=state,
            state_dir=state_dir,
            tick_basis_mtm_usd=tick_basis_mtm_usd,
            tick_costs_usd=tick_costs_usd,
            tick_funding_usd=tick_funding_usd,
            tick_idle_yield_usd=tick_idle_yield_usd,
            trade_rows=trade_rows,
            ts_ms=ts_ms,
        )
        _attach_external_snapshots(tk, eff_hip3_data_root, cfg, ts_ms)
        mark_positions(tk)
        apply_nav_guard(tk)
        evaluate_exits(tk)
        scan_candidates(tk)
        allocate_pairs(tk)
        return settle_tick(tk)
    finally:
        if own_client and http_client is not None:
            http_client.close()
