"""One idempotent micro-alpha paper tick: inputs -> bounce marks -> :00 exits -> :00 entries -> NAV guard -> bounce orders -> commit."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from hl_quant.apps.entry_halt import stop_entries
from hl_quant.apps.micro_alpha.accounting import _int_safe, build_summary
from hl_quant.apps.micro_alpha.bounce import close_bounce_positions, mark_bounce_orders, place_bounce_orders
from hl_quant.apps.micro_alpha.config import _adaptive_l2_clip_env_enabled, MicroAlphaPaperConfig
from hl_quant.apps.micro_alpha.context import MicroAlphaTick
from hl_quant.apps.micro_alpha.finalize import finalize_tick
from hl_quant.apps.micro_alpha.inputs import collect_inputs, open_book
from hl_quant.apps.micro_alpha.nav_guard import apply_nav_guard
from hl_quant.apps.micro_alpha.settlement_entries import open_settlements
from hl_quant.apps.micro_alpha.settlement_exits import close_settlements, write_closed_timelines
from hl_quant.apps.micro_alpha.settlement_screen import check_entry_window, screen_settlements
from hl_quant.apps.micro_alpha.state import _load_or_init_state
from hl_quant.common.num import opt_finite_float
from hl_quant.hl_liquidation_and_funding_alpha import LiquidationAndFundingAlphaSnapshot
from hl_quant.storage.paper_ledger import serialized_tick


# Module-level default (one frozen instance, as the former inline default argument).
_DEFAULT_CONFIG = MicroAlphaPaperConfig()


@serialized_tick
def run_micro_alpha_paper_tick(
    *,
    state_dir: Path,
    cfg: MicroAlphaPaperConfig = _DEFAULT_CONFIG,
    now_ms: int | None = None,
    snapshot: LiquidationAndFundingAlphaSnapshot | dict[str, Any] | None = None,
    snapshot_path: Path | None = None,
    live_marks: dict[str, float] | None = None,
    live_funding_hourly_bps: dict[str, float] | None = None,
    settled_funding_hourly_bps: dict[str, float] | None = None,
    live_betas: dict[str, float] | None = None,
    live_residual_vol_18m_bps: dict[str, float] | None = None,
    live_funding_micro_rows: list[dict[str, Any]] | None = None,
    live_oi_usd: dict[str, float] | None = None,
    live_bbo_spread_bps: dict[str, float] | None = None,
    live_impact_spread_bps: dict[str, float] | None = None,
    live_bbo_source_by_coin: dict[str, str] | None = None,
    onchain_snapshot_path: Path | None = None,
    live_candle_ranges: dict[str, tuple[float, float]] | None = None,
    live_l2_books: dict[str, Any] | None = None,
    enable_adaptive_l2_clip: bool | None = None,
    min_adaptive_clip_scale: float | None = None,
    min_adaptive_clip_usd: float | None = None,
    exit_only: bool = False,
) -> dict[str, Any]:
    """Run one idempotent :00 Settlement + H2 Liquidation-Wall Bounce paper tick."""
    eff_adaptive_l2_enabled = (
        bool(enable_adaptive_l2_clip)
        if enable_adaptive_l2_clip is not None
        else (
            bool(cfg.enable_adaptive_l2_clip)
            if cfg.enable_adaptive_l2_clip is not None
            else _adaptive_l2_clip_env_enabled()
        )
    )
    eff_min_adaptive_scale = max(
        0.05,
        min(
            1.0,
            float(
                min_adaptive_clip_scale
                if min_adaptive_clip_scale is not None
                else cfg.min_adaptive_clip_scale
            ),
        ),
    )
    eff_min_adaptive_usd = max(
        1.0, float(min_adaptive_clip_usd if min_adaptive_clip_usd is not None else cfg.min_adaptive_clip_usd)
    )
    live_l2_books_u: dict[str, Any] = {}
    if isinstance(live_l2_books, dict):
        for k, v in live_l2_books.items():
            c_u = str(k or "").strip().upper()
            if c_u and v is not None:
                live_l2_books_u[c_u] = v
    now_f = opt_finite_float(now_ms)
    ts_ms = int(now_f if now_f is not None else time.time() * 1000)
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
    state = _load_or_init_state(state_path, cfg)

    prev_ms = max(0, _int_safe(state.get("last_tick_ms"), 0))
    last_clamped_ms = max(0, _int_safe(state.get("last_clamped_ms"), 0))
    if cfg.min_tick_interval_ms > 0:
        same_prev_hour = prev_ms > 0 and (ts_ms - prev_ms) < cfg.min_tick_interval_ms
    else:
        same_prev_hour = prev_ms > 0 and (ts_ms // 3_600_000) <= (prev_ms // 3_600_000)
    same_clamped_hour = (
        bool(state.get("nav_guard_pending_ms"))
        and last_clamped_ms > 0
        and (ts_ms // 3_600_000) <= (last_clamped_ms // 3_600_000)
    )
    if same_prev_hour or same_clamped_hour:
        summary = build_summary(state)
        return {
            "status": "duplicate_hour_skipped",
            "tick": {
                "ts_ms": ts_ms,
                "dt_hours": 0.0,
                "equity_usd": state["equity_usd"],
                "open_positions": len(state.get("positions") or {}),
                "tick_funding_usd": 0.0,
                "tick_bounce_pnl_usd": 0.0,
                "tick_costs_usd": 0.0,
                "tick_net_pnl_usd": 0.0,
                "settlement_trades": 0,
                "bounce_opened": 0,
                "bounce_closed": 0,
                "nav_guard_triggered": bool(state.get("nav_guard_triggered", False)),
            },
            "state": state,
            "summary": summary,
            "trades": [],
        }

    entries_halted = stop_entries(state, state_dir, ts_ms)
    exit_only = exit_only or entries_halted

    tk = MicroAlphaTick(
        cfg=cfg,
        eff_adaptive_l2_enabled=eff_adaptive_l2_enabled,
        eff_min_adaptive_scale=eff_min_adaptive_scale,
        eff_min_adaptive_usd=eff_min_adaptive_usd,
        entries_halted=entries_halted,
        exit_only=exit_only,
        live_bbo_source_by_coin=live_bbo_source_by_coin,
        live_bbo_spread_bps=live_bbo_spread_bps,
        live_betas=live_betas,
        live_candle_ranges=live_candle_ranges,
        live_funding_hourly_bps=live_funding_hourly_bps,
        live_funding_micro_rows=live_funding_micro_rows,
        live_impact_spread_bps=live_impact_spread_bps,
        live_l2_books_u=live_l2_books_u,
        live_marks=live_marks,
        live_oi_usd=live_oi_usd,
        live_residual_vol_18m_bps=live_residual_vol_18m_bps,
        onchain_snapshot_path=onchain_snapshot_path,
        prev_ms=prev_ms,
        settled_funding_hourly_bps=settled_funding_hourly_bps,
        snapshot=snapshot,
        snapshot_path=snapshot_path,
        state=state,
        state_dir=state_dir,
        ts_ms=ts_ms,
    )
    collect_inputs(tk)
    open_book(tk)
    mark_bounce_orders(tk)
    close_settlements(tk)
    check_entry_window(tk)
    if not tk.exit_only and tk.entry_window_ok and tk.can_open_settlement:
        screen_settlements(tk)
        open_settlements(tk)
    apply_nav_guard(tk)
    write_closed_timelines(tk)
    close_bounce_positions(tk)
    place_bounce_orders(tk)
    return finalize_tick(tk)
