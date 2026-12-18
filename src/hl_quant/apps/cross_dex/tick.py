"""One idempotent cross-DEX paper tick: quotes -> MTM -> NAV guard -> exits -> spreads -> entries -> settle."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import httpx

from hl_quant import cross_dex_scanner as cds
from hl_quant.apps.cross_dex.config import CrossDexPaperConfig
from hl_quant.apps.cross_dex.context import CrossDexTick
from hl_quant.apps.cross_dex.entries import allocate_pairs
from hl_quant.apps.cross_dex.exits import evaluate_exits
from hl_quant.apps.cross_dex.history import scan_opportunities, update_spread_history
from hl_quant.apps.cross_dex.market import load_venue_quotes, settled_funding_by_position
from hl_quant.apps.cross_dex.pricing import _pair_gross_notional_usd
from hl_quant.apps.cross_dex.settlement import settle_tick
from hl_quant.apps.cross_dex.state import (
    _load_or_init_state,
    _resolve_canonical_blacklist,
    _soft_persistence_env_enabled,
)
from hl_quant.apps.cross_dex.valuation import apply_nav_guard, compute_venue_relief, mark_positions
from hl_quant.common.num import as_float, as_int
from hl_quant.hl_payback import accrue_idle_cash_reserve_yield
from hl_quant.storage.paper_ledger import serialized_tick

# Module-level default (one frozen instance, as the former inline default argument).
_DEFAULT_CONFIG = CrossDexPaperConfig()


@serialized_tick
def run_cross_dex_paper_tick(
    client: httpx.Client,
    *,
    state_dir: Path,
    cfg: CrossDexPaperConfig = _DEFAULT_CONFIG,
    now_ms: int | None = None,
    hl_quotes: dict[str, cds.DexMarketQuote] | None = None,
    lighter_quotes: dict[str, cds.DexMarketQuote] | None = None,
    extended_quotes: dict[str, cds.DexMarketQuote] | None = None,
    paradex_quotes: dict[str, cds.DexMarketQuote] | None = None,
    dydx_quotes: dict[str, cds.DexMarketQuote] | None = None,
    aster_quotes: dict[str, cds.DexMarketQuote] | None = None,
    variational_quotes: dict[str, cds.DexMarketQuote] | None = None,
    grvt_quotes: dict[str, cds.DexMarketQuote] | None = None,
    book_fetcher: Any = None,
    exit_only: bool = False,
    info_url: str = cds.HL_INFO_URL,
    bus_snapshot: dict[str, Any] | None = None,
    bus_data_root: Path | None = None,
    enable_soft_persistence_entry: bool | None = None,
    soft_persistence_starter_scale: float | None = None,
    soft_persistence_hurdle_mult: float | None = None,
) -> dict[str, Any]:
    """Run one idempotent Hyperliquid × Lighter × Extended L2 paper tick and update the ledger."""
    eff_soft_persist_enabled = (
        bool(enable_soft_persistence_entry)
        if enable_soft_persistence_entry is not None
        else (
            bool(cfg.enable_soft_persistence_entry)
            if cfg.enable_soft_persistence_entry is not None
            else _soft_persistence_env_enabled()
        )
    )
    eff_soft_persist_scale = max(
        0.05,
        min(
            1.0,
            float(
                soft_persistence_starter_scale
                if soft_persistence_starter_scale is not None
                else cfg.soft_persistence_starter_scale
            ),
        ),
    )
    eff_soft_persist_hurdle_mult = max(
        1.0,
        float(
            soft_persistence_hurdle_mult
            if soft_persistence_hurdle_mult is not None
            else cfg.soft_persistence_hurdle_mult
        ),
    )
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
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
                "dt_hours": 0.0,
                "equity_usd": state["equity_usd"],
                "liquidation_equity_usd": state.get("liquidation_equity_usd", state["equity_usd"]),
                "active_pairs": len(pos_snap),
                "gross_notional_usd": gross_snap,
                "gross_leverage": round(gross_snap / eq_snap, 3),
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
            "markets_scanned": {},
        }

    from hl_quant.hl_mm_avellaneda_stoikov import compute_passive_execution_quote

    quotes = load_venue_quotes(
        client,
        cfg=cfg,
        state_dir=state_dir,
        ts_ms=ts_ms,
        hl_quotes=hl_quotes,
        lighter_quotes=lighter_quotes,
        extended_quotes=extended_quotes,
        paradex_quotes=paradex_quotes,
        dydx_quotes=dydx_quotes,
        aster_quotes=aster_quotes,
        variational_quotes=variational_quotes,
        grvt_quotes=grvt_quotes,
        info_url=info_url,
        bus_snapshot=bus_snapshot,
        bus_data_root=bus_data_root,
    )
    hl_q = quotes.hl_q
    lt_q = quotes.lt_q
    ext_q = quotes.ext_q
    pdx_q = quotes.pdx_q
    dydx_q = quotes.dydx_q
    aster_q = quotes.aster_q
    var_q = quotes.var_q
    grvt_q = quotes.grvt_q
    venue_quotes = quotes.venue_quotes

    get_book = book_fetcher or (lambda dex, sym: cds.fetch_dex_l2_book(client, dex, sym, info_url=info_url))

    dt_cap_h = 168.0 if state.get("nav_guard_pending_ms") else 24.0
    dt_hours = max(0.0, min(dt_cap_h, (ts_ms - prev_ms) / 3_600_000.0)) if prev_ms > 0 else 0.0

    positions: dict[str, dict[str, Any]] = state.get("positions") or {}
    positions_backup = {k: dict(v) for k, v in positions.items()}
    prev_equity_start = as_float(state.get("equity_usd"), cfg.starting_capital_usd)
    locked_notional_start = sum(
        _pair_gross_notional_usd(p) / max(as_float(p.get("per_leg_leverage"), cfg.per_leg_leverage), 1.0)
        for p in positions.values()
    )
    prev_swept = as_float(state.get("swept_treasury_usd"), as_float(state.get("swept_to_treasury_usd"), 0.0))
    idle_accrual = accrue_idle_cash_reserve_yield(
        state,
        now_ms=ts_ms,
        locked_capital_usd=locked_notional_start,
        equity_usd=prev_equity_start,
        reserve_apr_pct=cfg.idle_cash_lending_apr_pct,
        data_root=state_dir.parent,
        has_open_positions=bool(positions),
        margin_buffer_share=cfg.margin_buffer_share,
        dt_cap_hours=dt_cap_h,
        prev_tick_ms=prev_ms,
        enabled=True,
    )
    last_idle_ms = int(idle_accrual["last_idle_accrual_ms"])
    eff_idle_apr_pct = float(idle_accrual["reserve_apr_pct"])
    tick_idle_yield_usd = float(idle_accrual["tick_reserve_yield_usd"])

    # 1. Mark-to-market & accrue funding on all currently open dual-leg pairs. The HL leg uses the
    # realized hourly settlements (``fundingHistory``) when live; snapshot rate x hours otherwise
    # (offline quotes, other venues, missing history) — a spike at tick time no longer stretches
    # over the whole 4h window.
    settled_hl = (
        settled_funding_by_position(
            client,
            positions,
            lambda p: [p.get("raw_hl_symbol") or p.get("coin")],
            prev_ms,
            ts_ms,
            cap_hours=dt_cap_h,
            info_url=info_url,
        )
        if hl_quotes is None
        else {}
    )
    tick = CrossDexTick(
        client=client,
        cfg=cfg,
        state_dir=state_dir,
        state=state,
        ts_ms=ts_ms,
        prev_ms=prev_ms,
        prev_risk_ms=prev_risk_ms,
        exit_only=exit_only,
        eff_soft_persist_enabled=eff_soft_persist_enabled,
        eff_soft_persist_scale=eff_soft_persist_scale,
        eff_soft_persist_hurdle_mult=eff_soft_persist_hurdle_mult,
        compute_passive_execution_quote=compute_passive_execution_quote,
        hl_q=hl_q,
        venue_quotes=venue_quotes,
        get_book=get_book,
        dt_cap_h=dt_cap_h,
        dt_hours=dt_hours,
        positions=positions,
        eff_idle_apr_pct=eff_idle_apr_pct,
        tick_idle_yield_usd=tick_idle_yield_usd,
    )
    mark_positions(tick, settled_hl)

    # Aggregate cross-margin pool solvency across ALL open pairs per venue (including held legs with
    # missing quotes valued at their last valid marks, and using actual remaining realized equity).
    compute_venue_relief(tick)

    # 1b. Bounded NAV Sanity Guard (clamp anomalous single-tick MTM jump until >= 1h confirmation)
    apply_nav_guard(tick, positions_backup)

    # 2. Exit pairs whose spread decayed below exit_apr_pct (or H1 combo once basis converged & carry low)
    exit_blacklist = _resolve_canonical_blacklist(cfg, now_ms=ts_ms)
    evaluate_exits(tick, exit_blacklist)

    # 3. Scan multi-venue opportunities (Lighter + Extended) and update persistence streaks
    all_opps = scan_opportunities(tick)
    spreads = update_spread_history(tick, all_opps)

    # 4. Evaluate candidates with Persistence Gate, Tight-L2 + Basis Gate, and H1 Basis+Carry Combo
    opened_coins, gated_stats = allocate_pairs(tick, all_opps=all_opps, exit_blacklist=exit_blacklist, spreads=spreads)

    # 5. Update portfolio equity & persist atomically
    return settle_tick(
        tick,
        prev_swept=prev_swept,
        last_idle_ms=last_idle_ms,
        opened_coins=opened_coins,
        gated_stats=gated_stats,
        markets_scanned={
            "hyperliquid": len(hl_q),
            "lighter": len(lt_q),
            "extended": len(ext_q),
            "paradex": len(pdx_q),
            "dydx": len(dydx_q),
            "aster": len(aster_q),
            "variational": len(var_q),
            "grvt": len(grvt_q),
        },
    )
