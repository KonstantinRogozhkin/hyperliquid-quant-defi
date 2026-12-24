"""Read-only Pendle Boros Fixed-Rate Funding Paper Sleeve for Hyperliquid.

Zero orders placed. Consumes ``hl_boros/snapshot.json`` (or an in-memory
``BorosScannerSnapshot`` / dict) and simulates:
- **Long YU** (pay fixed ``best_ask_apr_pct``, receive floating — capturing structural
  HL floor discounts such as ``HYPE`` or negative-ask ``BRENTOIL`` locks).
- **Short YU** (receive fixed ``best_bid_apr_pct``, pay floating).

All entries are gated by ``is_actionable``, ``days_to_maturity >= 7``, and
``compute_boros_ttm_lock_hurdle_apr``. Tracks implied-APR MTM decaying to ``0`` at
maturity, collateral margin usage, hourly idempotency, bounded NAV sanity guard,
and atomic JSON/Parquet persistence.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import html
import json
import math
from pathlib import Path
import time
from typing import Any

from hl_quant.alpha.carry.entry_economics import CarryAdmission, net_locked_roe
from hl_quant.apps.entry_halt import stop_entries
from hl_quant.storage.paper_ledger import (
    commit_paper_tick,
    read_paper_state,
    serialized_tick,
)
from hl_quant.hl_boros_fixed_funding import (
    BorosActiveMarket,
    BorosScannerSnapshot,
    DEFAULT_PERP_ROUND_TRIP_COST_BPS,
    SOLO_CEX_MIN_OI_USD,
    SOLO_CEX_MIN_VOLUME_24H_USD,
    classify_boros_market_venue,
    compute_boros_ttm_lock_hurdle_apr,
    is_boros_spread_market_meta,
)
from hl_quant.hl_payback import (
    accrue_idle_cash_reserve_yield,
    apply_idle_cash_reserve_sweep_to_state,
    resolve_live_reserve_benchmark_apr,
)
from hl_quant.hl_telemetry_diagnostics import record_gate_rejection
from hl_quant.common.num import as_float, as_int, opt_finite_float

# Legacy private aliases kept for backward-compatible external access
# (canonical implementations live in ``hl_quant.common``).
_f = as_float
_opt_f = opt_finite_float

NAV_GUARD_CONFIRM_MS = 3_600_000
HOURS_PER_YEAR = 8_760.0


@dataclass(frozen=True, slots=True)
class BorosPaperConfig:
    starting_capital_usd: float = 25_000.0
    max_slots: int = 4
    slot_notional_usd: float = 5_000.0
    collateral_margin_ratio: float = 0.25
    min_days_to_maturity: float = 7.0
    exit_days_to_maturity: float = 1.0
    base_edge_apr_pct: float = 2.0
    perp_round_trip_cost_bps: float = DEFAULT_PERP_ROUND_TRIP_COST_BPS
    boros_fee_bps: float = 10.0
    jump_buffer_apr_pct: float = 0.75
    max_breakeven_ttm_ratio: float = 0.25
    min_spread_apr_pct: float = 4.0
    hold_to_maturity: bool = True
    exit_edge_apr_pct: float = -25.0
    exit_confirm_ticks: int = 3
    min_entry_edge_apr_pct: float = 0.0
    max_payback_ttm_share: float = 0.40
    min_locked_roe_excess_over_tier0_pct: float = 3.0
    reserve_tier0_apr_pct: float | None = None
    max_missing_ticks: int = 3
    max_tick_nav_jump_pct: float = 8.0
    use_term_ewma_exit_reference: bool = False
    allow_spot_fallback_when_ewma_cold: bool = True  # Live CLI sets False to prevent 1h spot bypass during cold start
    floating_ewma_tau_hours: float = 72.0
    exit_inversion_hysteresis_hours: float | None = None
    min_hold_hours_before_exit: float = 0.0
    min_payback_hold_mult: float = 0.0  # > 0 (e.g. 1.5 in prod) floors early hold at min(72h, mult * min_payback_hours_at_entry)
    min_cum_neg_bleed_bps_for_exit: float = 0.0
    min_abs_fixed_apr_pct: float = 0.0
    require_exit_beats_cost: bool = True
    use_maker_entry_order: bool = False
    use_limit_exit_order: bool = False
    enable_idle_cash_sweep: bool = True
    idle_cash_lending_apr_pct: float | None = None
    margin_buffer_share: float = 0.04
    # Early Roll-Down take-profit, underwater legacy ROE exit & TTM margin recycling
    enable_roll_down_exit: bool = False
    roll_down_min_hold_hours: float = 24.0
    roll_down_min_implied_move_apr_pct: float = 4.0
    roll_down_min_exit_cost_mult: float = 2.5
    roll_down_target_irr_pct: float = 35.0
    roll_down_remaining_roe_buffer_pct: float = 2.0
    enable_underwater_legacy_exit: bool = False
    underwater_legacy_exit_gap_apr_pct: float = 3.0
    underwater_exit_cost_mult: float = 1.5
    underwater_require_nonpositive_edge: bool = True  # CLI sets False so positive-edge sub-Tier-0 ROE positions also unwind
    scale_boros_fee_by_ttm: bool = False  # CLI sets True: scale Boros protocol fee by TTM/365 per Pendle Boros YU spec
    include_perp_hedge_cost: bool = True  # CLI sets False for standalone Boros YU sleeve with no perp hedge leg
    enable_ttm_margin_recycling: bool = False
    ttm_margin_floor_ratio: float = 0.25
    block_short_yu_below_hl_baseline: bool = True
    hl_baseline_floor_apr_pct: float = 10.5
    short_yu_bear_float_max_apr_pct: float = 5.0
    use_market_margin_ratio: bool = False  # Prod CLI/scheduler enables True to price ROE/collateral from live Boros IM
    # Wave-3 A2-Asym production Boros Sandbox repairs (safe defaults preserve legacy unit tests; CLI/scheduler activates)
    allow_spread_markets: bool = True
    block_cex_long_yu: bool = False
    max_days_to_maturity: float = 0.0
    max_hl_slots: int = 0
    max_cex_slots: int = 0
    cex_min_entry_edge_apr_pct: float | None = None
    hype_max_slot_notional_usd: float = 0.0
    prefer_ewma_14d: bool = False
    use_market_cost_model: bool = False
    enable_settle_fee_accrual: bool = False
    htm_catastrophic_stop_nav_pct: float = 2.5
    child_clip_usd: float = 0.0  # Opt-in child clip size (USD) for concave impact + inter-clip decay modeling
    max_snapshot_age_hours: float = 6.0  # Guard against stale scanner snapshots (>0 blocks new entries & decays TTM)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_BOROS_SOLO_CEX_VENUES: frozenset[str] = frozenset({"gate", "binance", "okx", "bybit", "kucoin"})
_BOROS_STABLE_COLLATERALS: frozenset[str] = frozenset({"USDT0", "USDT", "USDC", "USD"})


def _resolve_boros_venue(mkt_or_pos: dict[str, Any]) -> str:
    """Resolve canonical Boros market venue (``hyperliquid``, ``lighter``, ``gate``, ``binance``, ``okx``, ``bybit``, ``kucoin``, ``spread``, or ``""``)."""
    explicit = str(mkt_or_pos.get("venue") or "").strip().lower()
    if explicit in {"hyperliquid", "lighter", "gate", "binance", "okx", "bybit", "kucoin", "spread"}:
        return explicit
    is_spread = _is_spread_market_row(mkt_or_pos)
    is_hl = bool(mkt_or_pos.get("is_hyperliquid", False))
    if not is_hl and not is_spread:
        nm = str(mkt_or_pos.get("name") or "").lower()
        sy = str(mkt_or_pos.get("symbol") or "").lower()
        if "hyperliquid" in nm or "hyperliquid" in sy or sy.startswith("hl-"):
            is_hl = True
    return classify_boros_market_venue(
        is_spread=is_spread,
        is_hl=is_hl,
        name=mkt_or_pos.get("name"),
        symbol=mkt_or_pos.get("symbol"),
    )


def _effective_market_margin_ratio(mkt_or_pos: dict[str, Any] | None, cfg: BorosPaperConfig) -> float:
    """Resolve effective Boros collateral margin ratio.

    When ``cfg.use_market_margin_ratio`` is enabled:
    - Prefer explicit ``safe_margin_ratio`` (true on-chain Boros IM with 3x safety buffer, floored at 2.5%).
    - Else compute on-chain Boros IM directly if ``k_im`` & ``days_to_maturity`` are present.
    - Else fall back to legacy ``est_margin_ratio`` / ``1/max_leverage`` floored at ``cfg.collateral_margin_ratio``.
    """
    base = max(0.01, min(1.0, float(cfg.collateral_margin_ratio)))
    if not cfg.use_market_margin_ratio or not isinstance(mkt_or_pos, dict):
        return base
    safe_mr = opt_finite_float(mkt_or_pos.get("safe_margin_ratio"))
    if safe_mr is not None and safe_mr > 0.0:
        return round(min(1.0, max(0.025, safe_mr)), 4)
    k_im = opt_finite_float(mkt_or_pos.get("k_im"))
    ttm_d = opt_finite_float(mkt_or_pos.get("days_to_maturity"))
    if k_im is not None and k_im > 0.0 and ttm_d is not None and ttm_d > 0.0:
        mf_pct = as_float(mkt_or_pos.get("margin_floor_pct"), 0.0)
        mark_pct = as_float(mkt_or_pos.get("mark_apr_pct"), as_float(mkt_or_pos.get("entry_fixed_apr_pct"), 0.0))
        t_thr_d = max(0.0, as_float(mkt_or_pos.get("t_thresh_days"), 0.0))
        eff_rate = max(abs(mark_pct), mf_pct) / 100.0
        eff_ttm_yr = max(ttm_d, t_thr_d) / 365.0
        if eff_rate > 0.0 and eff_ttm_yr > 0.0:
            im_s = eff_rate * eff_ttm_yr * k_im
            im_l = im_s + max(0.0, mark_pct / 100.0) * (ttm_d / 365.0)
            return round(min(1.0, max(0.025, 3.0 * max(im_s, im_l))), 4)
    est_mr = opt_finite_float(mkt_or_pos.get("est_margin_ratio"))
    if est_mr is None or est_mr <= 0.0:
        max_lev = opt_finite_float(mkt_or_pos.get("max_leverage"))
        if max_lev is not None and max_lev > 0.0:
            est_mr = 1.0 / max_lev
    if est_mr is not None and est_mr > 0.0:
        return round(min(1.0, max(base, est_mr)), 4)
    return base


def _recycled_margin_ratio(
    pos: dict[str, Any], fresh_market: dict[str, Any] | None, cfg: BorosPaperConfig,
) -> float:
    """Release collateral once per maturity change, subject to the entry buffer."""
    floor = max(0.10, min(1.0, float(cfg.ttm_margin_floor_ratio)))
    if cfg.use_market_margin_ratio:
        # Scanner IM already uses remaining maturity. Only fresh margin data can release cash.
        quoted = opt_finite_float((fresh_market or {}).get("safe_margin_ratio"))
        if quoted is not None and quoted > 0.0:
            required = _effective_market_margin_ratio(fresh_market, cfg)
            pos["safe_margin_ratio"] = required
        else:
            posted = max(as_float(pos.get("collateral_posted_usd")), as_float(pos.get("margin_locked_usd")))
            required = max(posted / pos["notional_usd"], _effective_market_margin_ratio(pos, cfg))
        entry_ratio = as_float(pos.get("est_margin_ratio"), required)
        return max(required, floor * entry_ratio)

    # Fixed-margin simulations use a linear approximation relative to entry.
    days = as_float(pos.get("days_to_maturity"))
    entry_days = as_float(pos.get("entry_days_to_maturity"))
    if entry_days <= 0.0:
        entry_days = max(days + as_float(pos.get("hours_held")) / 24.0, cfg.min_days_to_maturity, 1.0)
        pos["entry_days_to_maturity"] = round(entry_days, 3)
    return _effective_market_margin_ratio(pos, cfg) * max(floor, min(1.0, days / entry_days))


def _coin_margin_hedge_leg_bps(mkt_or_pos: dict[str, Any] | None, cfg: BorosPaperConfig) -> float:
    """Return one-way (4.5 bps of locked collateral) delta-hedge cost for coin-margined markets."""
    if not cfg.use_market_cost_model or not isinstance(mkt_or_pos, dict):
        return 0.0
    collat_sym = str(mkt_or_pos.get("collateral_symbol") or "").strip().upper()
    is_coin_margined = bool(collat_sym) and collat_sym not in {"USD", "USDC", "USDT", "USDT0"}
    if not is_coin_margined:
        return 0.0
    eff_mr = _effective_market_margin_ratio(mkt_or_pos, cfg)
    return 4.5 * eff_mr


def _concave_child_sliced_impact_bps(
    base_impact_bps: float,
    total_notional_usd: float,
    child_clip_usd: float,
    *,
    decay_rho: float = 0.25,
) -> float:
    """Compute realistic concave child-sliced book impact with residual inter-clip decay."""
    if child_clip_usd <= 0.0 or total_notional_usd <= child_clip_usd:
        return max(0.0, float(base_impact_bps))
    eff_base = max(0.25, float(base_impact_bps))
    n_clips = max(1, math.ceil(total_notional_usd / child_clip_usd))
    eff_clip = total_notional_usd / n_clips
    clip_imp = eff_base * ((eff_clip / total_notional_usd) ** 0.5)
    rho = max(0.0, min(0.8, float(decay_rho)))
    total_imp = sum(
        clip_imp * sum(rho ** (i - j) for j in range(i + 1))
        for i in range(n_clips)
    )
    return round(total_imp / n_clips, 4)


def _effective_boros_cost_bps(
    days_to_maturity: float,
    cfg: BorosPaperConfig,
    *,
    mkt: dict[str, Any] | None = None,
    used_l2_vwap_entry: bool | None = None,
    total_notional_usd: float | None = None,
) -> tuple[float, float, float, float, float]:
    """Return ``(rt_cost_bps, entry_cost_bps, exit_cost_bps, eff_perp_rt_bps, eff_boros_rt_bps)``."""
    eff_tot_ntl = (
        float(total_notional_usd)
        if (total_notional_usd is not None and total_notional_usd > 0.0)
        else float(cfg.slot_notional_usd)
    )
    eff_perp_rt = max(0.0, float(cfg.perp_round_trip_cost_bps)) if cfg.include_perp_hedge_cost else 0.0
    raw_boros = max(0.0, float(cfg.boros_fee_bps))
    if cfg.use_market_cost_model and isinstance(mkt, dict):
        ttm_yr = max(0.0, float(days_to_maturity)) / 365.0
        mkt_taker_bps = opt_finite_float(mkt.get("taker_fee_bps"))
        fee_per_leg_base = mkt_taker_bps if (mkt_taker_bps is not None and mkt_taker_bps > 0.0) else (0.5 * raw_boros)
        taker_leg_bps = fee_per_leg_base * ttm_yr
        entry_fee_bps = 0.0 if cfg.use_maker_entry_order else taker_leg_bps
        exit_fee_bps = (0.5 if cfg.use_limit_exit_order else 1.0) * taker_leg_bps
        l2_half_apr = opt_finite_float(mkt.get("l2_half_spread_apr_pct"))
        if l2_half_apr is not None and l2_half_apr >= 0.0:
            l2_half_bps = l2_half_apr * ttm_yr * 100.0
        else:
            l2_half_bps = 0.5
        vwap_entry_used = (
            bool(used_l2_vwap_entry)
            if used_l2_vwap_entry is not None
            else bool(mkt.get("used_l2_vwap_entry"))
        )
        entry_book_bps = 0.0 if (cfg.use_maker_entry_order or vwap_entry_used) else l2_half_bps
        exit_book_bps = (0.5 if cfg.use_limit_exit_order else 1.0) * l2_half_bps
        if cfg.child_clip_usd > 0.0:
            if (not cfg.use_maker_entry_order) and (not vwap_entry_used) and entry_book_bps > 0.0:
                entry_book_bps = _concave_child_sliced_impact_bps(
                    entry_book_bps,
                    eff_tot_ntl,
                    cfg.child_clip_usd,
                )
            exit_book_bps = _concave_child_sliced_impact_bps(exit_book_bps, eff_tot_ntl, cfg.child_clip_usd)
        coin_hedge_leg_bps = _coin_margin_hedge_leg_bps(mkt, cfg)
        entry_bps = 0.5 * eff_perp_rt + entry_fee_bps + entry_book_bps + coin_hedge_leg_bps
        exit_bps = 0.5 * eff_perp_rt + exit_fee_bps + exit_book_bps + coin_hedge_leg_bps
        rt_bps = entry_bps + exit_bps
        boros_only = entry_fee_bps + exit_fee_bps + entry_book_bps + exit_book_bps + 2.0 * coin_hedge_leg_bps
        return rt_bps, entry_bps, exit_bps, eff_perp_rt, boros_only
    if not cfg.scale_boros_fee_by_ttm and cfg.include_perp_hedge_cost:
        exit_boros = (0.25 if cfg.use_limit_exit_order else 0.5) * raw_boros
        exit_bps = 0.5 * eff_perp_rt + exit_boros
        if cfg.use_maker_entry_order:
            entry_bps = 0.5 * eff_perp_rt
            rt_bps = entry_bps + exit_bps
            return rt_bps, entry_bps, exit_bps, eff_perp_rt, exit_boros
        rt_bps = eff_perp_rt + raw_boros
        entry_bps = 0.5 * rt_bps
        return rt_bps, entry_bps, exit_bps, eff_perp_rt, raw_boros
    ttm_scale = min(1.0, max(0.05, max(0.0, float(days_to_maturity)) / 365.0)) if cfg.scale_boros_fee_by_ttm else 1.0
    eff_boros_rt = raw_boros * ttm_scale
    # Include a realistic 0.5 bps/leg YU book-crossing floor when perp hedge cost is excluded or TTM-scaled.
    book_entry_bps = 0.0 if cfg.use_maker_entry_order else 0.5
    book_exit_bps = 0.25 if cfg.use_limit_exit_order else 0.5
    if cfg.child_clip_usd > 0.0:
        if not cfg.use_maker_entry_order:
            book_entry_bps = _concave_child_sliced_impact_bps(book_entry_bps, eff_tot_ntl, cfg.child_clip_usd)
        book_exit_bps = _concave_child_sliced_impact_bps(book_exit_bps, eff_tot_ntl, cfg.child_clip_usd)
    entry_boros = 0.0 if cfg.use_maker_entry_order else 0.5 * eff_boros_rt
    entry_bps = 0.5 * eff_perp_rt + entry_boros + book_entry_bps
    exit_boros = (0.25 if cfg.use_limit_exit_order else 0.5) * eff_boros_rt
    exit_bps = 0.5 * eff_perp_rt + exit_boros + book_exit_bps
    rt_bps = entry_bps + exit_bps
    return rt_bps, entry_bps, exit_bps, eff_perp_rt, entry_boros + exit_boros + book_entry_bps + book_exit_bps


def _sanitize_boros_position(raw_pos: dict[str, Any], cfg: BorosPaperConfig) -> dict[str, Any]:
    pos = dict(raw_pos)
    pos["low_edge_streak"] = max(0, as_int(pos.get("low_edge_streak"), 0))
    pos["missing_ticks"] = max(0, as_int(pos.get("missing_ticks"), 0))
    pos["opened_ms"] = max(0, as_int(pos.get("opened_ms"), 0))
    pos["notional_usd"] = max(0.0, as_float(pos.get("notional_usd"), cfg.slot_notional_usd))
    pos["collateral_posted_usd"] = max(0.0, as_float(pos.get("collateral_posted_usd"), 0.0))
    pos["margin_locked_usd"] = max(0.0, as_float(pos.get("margin_locked_usd"), pos["collateral_posted_usd"]))
    entry_fixed = as_float(pos.get("entry_fixed_apr_pct"), 0.0)
    pos["entry_fixed_apr_pct"] = entry_fixed
    last_float = as_float(pos.get("last_floating_apr_pct"), entry_fixed)
    pos["last_floating_apr_pct"] = last_float
    pos["ewma_floating_apr_pct"] = as_float(pos.get("ewma_floating_apr_pct"), last_float)
    pos["last_mark_apr_pct"] = as_float(pos.get("last_mark_apr_pct"), last_float)
    pos["days_to_maturity"] = max(0.0, as_float(pos.get("days_to_maturity"), 0.0))
    pos["hours_to_maturity"] = round(pos["days_to_maturity"] * 24.0, 2)
    inv_since = as_int(pos.get("edge_inverted_since_ms"), 0)
    pos["edge_inverted_since_ms"] = inv_since if inv_since > 0 else None
    pos["edge_inverted_hours"] = max(0.0, as_float(pos.get("edge_inverted_hours"), 0.0))
    for opt_k in (
        "breakeven_days",
        "spread_abs_apr_pct",
        "hurdle_apr_pct",
        "entry_edge_apr_pct",
        "cum_neg_bleed_bps",
        "min_payback_hours_at_entry",
        "gross_locked_roe_apr_pct",
        "spread_apr_pct",
        "live_spread_apr_pct",
    ):
        if opt_k in pos:
            pos[opt_k] = as_float(pos.get(opt_k), 0.0)
    pos["mtm_value_usd"] = as_float(pos.get("mtm_value_usd"), 0.0)
    pos["hours_held"] = max(0.0, as_float(pos.get("hours_held"), 0.0))
    pos["cum_funding_usd"] = as_float(pos.get("cum_funding_usd"), 0.0)
    pos["cum_cost_usd"] = as_float(pos.get("cum_cost_usd"), 0.0)
    pos["is_spread_market"] = bool(pos.get("is_spread_market", False))
    pos["floating_reference_source"] = str(pos.get("floating_reference_source") or "boros_api")
    pos["net_pnl_usd"] = as_float(
        pos.get("net_pnl_usd"),
        pos["cum_funding_usd"] + pos["mtm_value_usd"] - pos["cum_cost_usd"],
    )
    for k, v in list(pos.items()):
        if isinstance(v, float) and not math.isfinite(v):
            pos[k] = 0.0
    return pos


def _load_or_init_state(state_path: Path, cfg: BorosPaperConfig) -> dict[str, Any]:
    st = read_paper_state(state_path)
    if st is not None:
        start_cap = as_float(st.get("starting_capital_usd"), cfg.starting_capital_usd)
        if start_cap <= 0.0:
            start_cap = cfg.starting_capital_usd
        st["starting_capital_usd"] = start_cap
        st["equity_usd"] = as_float(st.get("equity_usd"), start_cap)
        st["hwm_equity_usd"] = max(start_cap, as_float(st.get("hwm_equity_usd"), st["equity_usd"]), st["equity_usd"])
        st["max_dd_pct"] = max(0.0, as_float(st.get("max_dd_pct"), 0.0))
        st["current_dd_pct"] = max(0.0, as_float(st.get("current_dd_pct"), 0.0))
        st["cum_funding_usd"] = as_float(st.get("cum_funding_usd"), 0.0)
        st["cum_mtm_usd"] = as_float(st.get("cum_mtm_usd"), 0.0)
        st["cum_costs_usd"] = as_float(st.get("cum_costs_usd"), 0.0)
        st["last_tick_ms"] = as_int(st.get("last_tick_ms"), 0)
        st["last_clamped_ms"] = as_int(st.get("last_clamped_ms"), 0)
        raw_positions = st.get("positions")
        if isinstance(raw_positions, dict):
            st["positions"] = {
                str(mid): _sanitize_boros_position(pos_v, cfg)
                for mid, pos_v in raw_positions.items()
                if isinstance(pos_v, dict)
            }
        else:
            st["positions"] = {}
        st["closed_trades_count"] = max(0, as_int(st.get("closed_trades_count"), 0))
        st["nav_guard_triggers"] = max(0, as_int(st.get("nav_guard_triggers"), 0))
        st["nav_guard_triggered"] = bool(st.get("nav_guard_triggered", False))
        st["nav_guard_reason"] = str(st.get("nav_guard_reason") or "")
        ng_pend = as_int(st.get("nav_guard_pending_ms"), 0)
        st["nav_guard_pending_ms"] = ng_pend if ng_pend > 0 else None
        st["nav_guard_pending_ret_pct"] = opt_finite_float(st.get("nav_guard_pending_ret_pct"))
        st["free_collateral_usd"] = max(0.0, as_float(st.get("free_collateral_usd"), st["equity_usd"]))
        st["cum_idle_yield_usd"] = max(0.0, as_float(st.get("cum_idle_yield_usd"), as_float(st.get("reserve_yield_usd"), 0.0)))
        st["reserve_yield_usd"] = st["cum_idle_yield_usd"]
        st["idle_cash_yield_usd"] = st["cum_idle_yield_usd"]
        st["cum_tier0_lending_yield_usd"] = max(
            st["cum_idle_yield_usd"], as_float(st.get("cum_tier0_lending_yield_usd"), 0.0)
        )
        st["last_idle_accrual_ms"] = max(0, as_int(st.get("last_idle_accrual_ms"), 0))
        st["signals_passed_count"] = max(0, as_int(st.get("signals_passed_count"), 0))
        st["total_evaluated"] = max(0, as_int(st.get("total_evaluated"), 0))
        if not isinstance(st.get("gate_rejections"), dict):
            st["gate_rejections"] = {}
        if not isinstance(st.get("recent_gate_rejections"), list):
            st["recent_gate_rejections"] = []
        if not isinstance(st.get("boros_gate_rejections_detail"), dict):
            st["boros_gate_rejections_detail"] = {}
        raw_ewma = st.get("floating_ewma_by_market")
        if isinstance(raw_ewma, dict):
            clean_ewma: dict[str, dict[str, Any]] = {}
            for mk_id, rec in raw_ewma.items():
                if isinstance(rec, dict):
                    v_opt = opt_finite_float(rec.get("val"))
                    if v_opt is not None:
                        ew_entry: dict[str, Any] = {
                            "val": round(v_opt, 4),
                            "last_ms": max(0, as_int(rec.get("last_ms"), 0)),
                            "samples": max(1, as_int(rec.get("samples"), 1)),
                        }
                        src_raw = str(rec.get("source") or "").strip().lower()
                        if src_raw in {"external", "internal"}:
                            ew_entry["source"] = src_raw
                        clean_ewma[str(mk_id)] = ew_entry
            st["floating_ewma_by_market"] = clean_ewma
        else:
            st["floating_ewma_by_market"] = {}
        return st
    return {
        "starting_capital_usd": cfg.starting_capital_usd,
        "equity_usd": cfg.starting_capital_usd,
        "hwm_equity_usd": cfg.starting_capital_usd,
        "max_dd_pct": 0.0,
        "current_dd_pct": 0.0,
        "cum_funding_usd": 0.0,
        "cum_mtm_usd": 0.0,
        "cum_costs_usd": 0.0,
        "cum_idle_yield_usd": 0.0,
        "cum_tier0_lending_yield_usd": 0.0,
        "reserve_yield_usd": 0.0,
        "idle_cash_yield_usd": 0.0,
        "idle_cash_usd": cfg.starting_capital_usd,
        "free_cash_usd": 0.0,
        "swept_treasury_usd": cfg.starting_capital_usd,
        "swept_to_treasury_usd": cfg.starting_capital_usd,
        "pooled_treasury_usd": cfg.starting_capital_usd,
        "reserve_apr_pct": 0.0,
        "treasury_lending_apr_pct": 0.0,
        "last_idle_accrual_ms": 0,
        "last_tick_ms": 0,
        "last_clamped_ms": 0,
        "positions": {},
        "floating_ewma_by_market": {},
        "gate_rejections": {},
        "recent_gate_rejections": [],
        "boros_gate_rejections_detail": {},
        "signals_passed_count": 0,
        "total_evaluated": 0,
        "closed_trades_count": 0,
        "nav_guard_triggers": 0,
        "nav_guard_triggered": False,
        "nav_guard_reason": "",
        "nav_guard_pending_ms": None,
        "nav_guard_pending_ret_pct": None,
    }


def _normalize_market(raw: BorosActiveMarket | dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw, BorosActiveMarket):
        return raw.to_dict()
    return dict(raw)


def _load_snapshot(
    snapshot: BorosScannerSnapshot | dict[str, Any] | None,
    snapshot_path: Path | None,
    state_dir: Path,
) -> tuple[int, list[dict[str, Any]]]:
    if snapshot is not None:
        if isinstance(snapshot, BorosScannerSnapshot):
            return int(as_float(snapshot.observed_at_ms, 0.0)), [_normalize_market(m) for m in snapshot.markets]
        obs = int(as_float(snapshot.get("observed_at_ms"), 0.0))
        raw_mkts = snapshot.get("markets") or []
        return obs, [_normalize_market(m) for m in raw_mkts if isinstance(m, (dict, BorosActiveMarket))]

    candidates = [snapshot_path] if snapshot_path is not None else [state_dir.parent / "hl_boros" / "snapshot.json"]
    for p in candidates:
        if p is not None and p.is_file():
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(doc, dict):
                    obs = int(as_float(doc.get("observed_at_ms"), 0.0))
                    raw_mkts = doc.get("markets") or []
                    return obs, [_normalize_market(m) for m in raw_mkts if isinstance(m, dict)]
            except Exception:
                continue
    return 0, []


def compute_implied_apr_mtm_usd(
    side: str,
    entry_fixed_apr_pct: float,
    mark_apr_pct: float,
    days_to_maturity: float,
    notional_usd: float,
) -> float:
    """Compute implied-APR MTM value of a YU position, decaying linearly to 0 at maturity."""
    ttm_years = max(0.0, float(days_to_maturity)) / 365.0
    if ttm_years <= 0.0 or notional_usd <= 0.0:
        return 0.0
    side_sign = 1.0 if side == "long_yu" else -1.0
    return side_sign * ((mark_apr_pct - entry_fixed_apr_pct) / 100.0) * ttm_years * notional_usd


def build_summary(state: dict[str, Any]) -> dict[str, Any]:
    """Build the standardized Autopilot/API/metrics summary dict."""
    start_cap = max(as_float(state.get("starting_capital_usd"), 1.0), 1e-9)
    equity = as_float(state.get("equity_usd"), start_cap)
    net_pnl = equity - start_cap
    ret_pct = (net_pnl / start_cap) * 100.0
    positions = state.get("positions") or {}
    gross_notional = sum(max(0.0, as_float(p.get("notional_usd"))) for p in positions.values())
    leverage = gross_notional / max(equity, 1.0)
    reserve_yield = max(0.0, as_float(state.get("cum_idle_yield_usd"), as_float(state.get("reserve_yield_usd"), 0.0)))
    return {
        "equity_usd": round(equity, 4),
        "starting_capital_usd": round(start_cap, 4),
        "return_pct": round(ret_pct, 4),
        "net_pnl_usd": round(net_pnl, 4),
        "funding_pnl_usd": round(as_float(state.get("cum_funding_usd")), 4),
        "basis_pnl_usd": round(as_float(state.get("cum_mtm_usd")), 4),
        "mtm_pnl_usd": round(as_float(state.get("cum_mtm_usd")), 4),
        "open_mtm_value_usd": round(sum(as_float(p.get("mtm_value_usd")) for p in positions.values()), 4),
        "reserve_yield_usd": round(reserve_yield, 4),
        "idle_cash_usd": round(max(0.0, as_float(state.get("idle_cash_usd"), as_float(state.get("swept_treasury_usd"), 0.0))), 4),
        "reserve_apr_pct": round(max(0.0, as_float(state.get("reserve_apr_pct"), as_float(state.get("treasury_lending_apr_pct"), 0.0))), 4),
        "costs_usd": round(as_float(state.get("cum_costs_usd")), 4),
        "open_positions": len(positions),
        "leverage": round(leverage, 4),
        "max_dd_pct": round(as_float(state.get("max_dd_pct")), 4),
        "current_dd_pct": round(as_float(state.get("current_dd_pct")), 4),
        "share_price": round(equity / start_cap, 6),
        "nav_guard_active": bool(state.get("nav_guard_triggered", False)),
    }


def _is_spread_market_row(mkt: dict[str, Any]) -> bool:
    return is_boros_spread_market_meta(
        explicit_flag=mkt.get("is_spread_market"),
        name=mkt.get("name"),
        symbol=mkt.get("symbol"),
    )


def _extract_external_ewma_float(
    mkt: dict[str, Any],
    *,
    is_spread_row: bool,
    prefer_14d: bool = False,
) -> float | None:
    """Resolve pre-computed 72h / 7d / 14d EWMA floating APR (%) for HL, CEX, and GATE spread markets."""
    if is_spread_row:
        if prefer_14d:
            val14 = opt_finite_float(mkt.get("ewma_14d_floating_apr_pct"))
            if val14 is not None and str(mkt.get("floating_reference_source") or "") == "hl_minus_gate_live":
                return val14
        hl_ew72 = opt_finite_float(mkt.get("hl_ewma_72h_floating_apr_pct"))
        gate_ew72 = opt_finite_float(mkt.get("gate_ewma_72h_floating_apr_pct"))
        if hl_ew72 is not None and gate_ew72 is not None:
            return hl_ew72 - gate_ew72
        hl_ew7 = opt_finite_float(mkt.get("hl_ewma_7d_floating_apr_pct"))
        gate_ew7 = opt_finite_float(mkt.get("gate_ewma_7d_floating_apr_pct"))
        if hl_ew7 is not None and gate_ew7 is not None:
            return hl_ew7 - gate_ew7
        for key in ("spread_ewma_72h_floating_apr_pct", "spread_ewma_7d_floating_apr_pct"):
            val = opt_finite_float(mkt.get(key))
            if val is not None:
                return val
        if str(mkt.get("floating_reference_source") or "") == "hl_minus_gate_live":
            for key in ("ewma_72h_floating_apr_pct", "ewma_7d_floating_apr_pct"):
                val = opt_finite_float(mkt.get(key))
                if val is not None:
                    return val
        return None
    venue = _resolve_boros_venue(mkt)
    is_hl_row = (not is_spread_row) and (
        venue == "hyperliquid" or (venue == "" and bool(mkt.get("is_hyperliquid", False)))
    )
    if prefer_14d:
        keys = (
            ("ewma_14d_floating_apr_pct", "ewma_7d_floating_apr_pct", "ewma_72h_floating_apr_pct", "hl_ewma_72h_floating_apr_pct")
            if is_hl_row
            else ("ewma_14d_floating_apr_pct", "ewma_7d_floating_apr_pct", "ewma_72h_floating_apr_pct")
        )
    else:
        keys = (
            ("ewma_72h_floating_apr_pct", "hl_ewma_72h_floating_apr_pct", "ewma_7d_floating_apr_pct", "ewma_14d_floating_apr_pct")
            if is_hl_row
            else ("ewma_72h_floating_apr_pct", "ewma_7d_floating_apr_pct", "ewma_14d_floating_apr_pct")
        )
    for key in keys:
        val = opt_finite_float(mkt.get(key))
        if val is not None:
            return val
    return None


def _resolve_live_floating_apr(mkt: dict[str, Any], *, is_spread_mkt: bool) -> float | None:
    """Resolve live floating APR with consistent ``floating_reference_source`` semantics across eval, EWMA, and accrual."""
    ref_source = str(mkt.get("floating_reference_source") or "boros_api")
    spread_flt = opt_finite_float(mkt.get("spread_floating_apr_pct"))
    floating_apr = opt_finite_float(mkt.get("floating_apr_pct"))
    if is_spread_mkt and spread_flt is not None and (floating_apr is None or ref_source == "hl_minus_gate_live"):
        return spread_flt
    return floating_apr


def _settlement_apr(raw: Any, spread: bool, cfg: BorosPaperConfig) -> float:
    if not cfg.enable_settle_fee_accrual:
        return 0.0
    value = opt_finite_float(raw)
    return max(0.0, value) if value is not None else (0.20 if spread else 0.10)


def _evaluate_candidate_full(
    mkt: dict[str, Any],
    cfg: BorosPaperConfig,
    *,
    ewma_floating_apr_pct: float | None = None,
    tier0_apr_pct: float = 10.42,
    net_entry_guard: bool = False,
) -> tuple[dict[str, Any] | None, str | None, str, list[str]]:
    """Evaluate all entry gates without early return once quotes exist so co-failing masks are preserved."""
    if not bool(mkt.get("is_actionable", True)):
        return None, "illiquid_or_inactive", "is_actionable=False", ["illiquid_or_inactive"]
    is_spread_mkt = _is_spread_market_row(mkt)
    venue = _resolve_boros_venue(mkt)
    if is_spread_mkt and not cfg.allow_spread_markets:
        return None, "spread_market_disabled", "is_spread_market=True", ["spread_market_disabled"]
    if (not is_spread_mkt) and venue in _BOROS_SOLO_CEX_VENUES:
        oi_opt = opt_finite_float(mkt.get("notional_oi"))
        vol_opt = opt_finite_float(mkt.get("volume_24h"))
        if (oi_opt is not None and oi_opt < SOLO_CEX_MIN_OI_USD) or (
            vol_opt is not None and vol_opt < SOLO_CEX_MIN_VOLUME_24H_USD
        ):
            return (
                None,
                "illiquid_or_inactive",
                f"cex_liq_below_floor(oi={oi_opt},vol={vol_opt})",
                ["illiquid_or_inactive"],
            )
    days = as_float(mkt.get("days_to_maturity"), 0.0)
    if days < cfg.min_days_to_maturity:
        return None, "ttm_below_min_days", f"days={days:.2f}<{cfg.min_days_to_maturity:.2f}", ["ttm_below_min_days"]
    if cfg.max_days_to_maturity > 0.0 and days > cfg.max_days_to_maturity:
        return None, "ttm_above_max_days", f"days={days:.2f}>{cfg.max_days_to_maturity:.2f}", ["ttm_above_max_days"]
    hours_to_maturity = days * 24.0

    ref_source = str(mkt.get("floating_reference_source") or "boros_api")
    floating_apr = _resolve_live_floating_apr(mkt, is_spread_mkt=is_spread_mkt)
    if floating_apr is None:
        return None, "missing_floating_rate", "floating_apr=None", ["missing_floating_rate"]
    if is_spread_mkt and abs(floating_apr) < 1e-6 and (ewma_floating_apr_pct is None or abs(ewma_floating_apr_pct) > 0.5):
        return None, "missing_floating_rate", "spread_floating_zero_mismatch", ["missing_floating_rate"]

    if cfg.use_term_ewma_exit_reference and ewma_floating_apr_pct is None and not cfg.allow_spot_fallback_when_ewma_cold:
        return None, "ewma_warmup_pending", "ewma_floating_apr_pct=None", ["ewma_warmup_pending"]

    ref_float = (
        ewma_floating_apr_pct
        if (cfg.use_term_ewma_exit_reference and ewma_floating_apr_pct is not None)
        else floating_apr
    )
    raw_bid_apr = opt_finite_float(mkt.get("best_bid_apr_pct"))
    raw_ask_apr = opt_finite_float(mkt.get("best_ask_apr_pct"))
    vwap_bid_apr = opt_finite_float(mkt.get("bid_vwap_25k_apr_pct"))
    vwap_ask_apr = opt_finite_float(mkt.get("ask_vwap_25k_apr_pct"))
    raw_mid_apr = opt_finite_float(mkt.get("mid_apr_pct"))

    # Align entry pricing with execution mode:
    # - Taker entry (use_maker_entry_order=False): price against $25k L2 VWAP (fallback BBO) so book impact is exact.
    # - Passive maker entry (use_maker_entry_order=True): evaluate edge conservatively against BBO, then price
    #   resting fill at clamped mid (consistent with 0.0 bps maker crossing cost in _effective_boros_cost_bps).
    used_l2_vwap_bid = False
    used_l2_vwap_ask = False
    if cfg.use_maker_entry_order:
        bid_apr = raw_bid_apr
        ask_apr = raw_ask_apr
    else:
        if vwap_bid_apr is not None:
            bid_apr = vwap_bid_apr
            used_l2_vwap_bid = True
        else:
            bid_apr = raw_bid_apr
        if vwap_ask_apr is not None:
            ask_apr = vwap_ask_apr
            used_l2_vwap_ask = True
        else:
            ask_apr = raw_ask_apr

    # Verify entry edge against BOTH EWMA floating rate (ref_float) and live instantaneous
    # floating rate (floating_apr) so a lagging EWMA never triggers an instant-negative-carry entry.
    long_edge_ewma = (ref_float - ask_apr) if ask_apr is not None else None
    long_edge_live = (floating_apr - ask_apr) if ask_apr is not None else None
    long_edge = (
        min(long_edge_ewma, long_edge_live)
        if (long_edge_ewma is not None and long_edge_live is not None)
        else None
    )
    short_edge_ewma = (bid_apr - ref_float) if bid_apr is not None else None
    short_edge_live = (bid_apr - floating_apr) if bid_apr is not None else None
    short_edge = (
        min(short_edge_ewma, short_edge_live)
        if (short_edge_ewma is not None and short_edge_live is not None)
        else None
    )
    raw_candidates = [e for e in (long_edge, short_edge) if e is not None and math.isfinite(e)]
    raw_best_edge: float | None = max(raw_candidates) if raw_candidates else None
    if long_edge is not None and long_edge <= 0.0:
        long_edge = None
    if short_edge is not None and short_edge <= 0.0:
        short_edge = None
    is_cex_solo = (not is_spread_mkt) and venue in _BOROS_SOLO_CEX_VENUES
    if cfg.block_cex_long_yu and is_cex_solo:
        long_edge = None
    is_hl_floor_venue = (not is_spread_mkt) and (
        venue == "hyperliquid" or (venue == "" and bool(mkt.get("is_hyperliquid", True)))
    )
    is_lighter_floor_venue = (not is_spread_mkt) and venue == "lighter"
    short_blocked_by_baseline = False
    if cfg.block_short_yu_below_hl_baseline and (is_hl_floor_venue or is_lighter_floor_venue) and bid_apr is not None:
        eff_floor_apr = 10.0 if is_lighter_floor_venue else float(cfg.hl_baseline_floor_apr_pct)
        if bid_apr < eff_floor_apr:
            ew14_chk = opt_finite_float(mkt.get("ewma_14d_floating_apr_pct"))
            ew72_chk = opt_finite_float(mkt.get("ewma_72h_floating_apr_pct"))
            bear_14d_ok = (ew14_chk if ew14_chk is not None else ref_float) < float(cfg.short_yu_bear_float_max_apr_pct)
            bear_72h_ok = (ew72_chk if ew72_chk is not None else ref_float) < 6.0
            bear_live_ok = floating_apr < 8.0
            if not (bear_14d_ok and bear_72h_ok and bear_live_ok):
                if short_edge is not None:
                    short_blocked_by_baseline = True
                short_edge = None

    best_side: str | None = None
    best_edge = -math.inf
    entry_fixed_apr = 0.0
    if long_edge is not None and long_edge > best_edge:
        best_side = "long_yu"
        best_edge = long_edge
        entry_fixed_apr = ask_apr  # type: ignore[assignment]
    if short_edge is not None and short_edge > best_edge:
        best_side = "short_yu"
        best_edge = short_edge
        entry_fixed_apr = bid_apr  # type: ignore[assignment]
    used_l2_vwap_entry = (
        used_l2_vwap_ask
        if best_side == "long_yu"
        else (used_l2_vwap_bid if best_side == "short_yu" else False)
    )
    rt_cost_bps, _entry_bps_c, _exit_bps_c, eff_perp_rt_c, eff_boros_rt_c = _effective_boros_cost_bps(
        days, cfg, mkt=mkt, used_l2_vwap_entry=used_l2_vwap_entry
    )
    hurdle = compute_boros_ttm_lock_hurdle_apr(
        days,
        base_edge_apr_pct=cfg.base_edge_apr_pct,
        perp_rt_cost_bps=eff_perp_rt_c,
        boros_fee_bps=eff_boros_rt_c,
        jump_buffer_apr_pct=cfg.jump_buffer_apr_pct,
    )
    if best_side is not None and cfg.use_maker_entry_order and raw_bid_apr is not None and raw_ask_apr is not None and raw_ask_apr >= raw_bid_apr:
        passive_mid = (
            min(raw_ask_apr, max(raw_bid_apr, raw_mid_apr))
            if raw_mid_apr is not None
            else (0.5 * (raw_bid_apr + raw_ask_apr))
        )
        entry_fixed_apr = round(passive_mid, 4)

    eff_mr = _effective_market_margin_ratio(mkt, cfg)
    raw_min_edge_for_venue = (
        float(cfg.cex_min_entry_edge_apr_pct)
        if (is_cex_solo and cfg.cex_min_entry_edge_apr_pct is not None)
        else float(cfg.min_entry_edge_apr_pct)
    )
    if cfg.use_market_margin_ratio and raw_min_edge_for_venue > 0.0 and eff_mr < float(cfg.collateral_margin_ratio):
        # Evaluate hurdle relative to locked collateral margin (eff_mr already includes 3x VM buffer)
        # rather than full unlevered YU notional, preserving fee amortization + Tier-0 ROE excess.
        amort_cost_apr = (rt_cost_bps / 100.0) * (365.0 / max(days, 1.0))
        req_roe_apr = float(tier0_apr_pct) + max(0.0, float(cfg.min_locked_roe_excess_over_tier0_pct))
        margin_hurdle_edge = eff_mr * req_roe_apr + amort_cost_apr
        scaled_edge = raw_min_edge_for_venue * (eff_mr / max(float(cfg.collateral_margin_ratio), 0.25))
        min_edge_for_venue = min(raw_min_edge_for_venue, max(0.75, margin_hurdle_edge, scaled_edge))
        eff_hurdle = min_edge_for_venue
    else:
        min_edge_for_venue = raw_min_edge_for_venue
        eff_hurdle = (
            min_edge_for_venue
            if (is_cex_solo and cfg.cex_min_entry_edge_apr_pct is not None)
            else max(hurdle, min_edge_for_venue)
        )
    if best_side is None or entry_fixed_apr is None or best_edge <= 0.0:
        if short_blocked_by_baseline and raw_best_edge is not None:
            det_str = f"edge={raw_best_edge:+.2f}%(short_below_baseline)<hurdle={eff_hurdle:.2f}%"
        elif raw_best_edge is not None:
            det_str = f"edge={raw_best_edge:+.2f}%<hurdle={eff_hurdle:.2f}%"
        else:
            det_str = f"edge=no_quote<hurdle={eff_hurdle:.2f}%"
        return None, "ewma_edge_below_hurdle", det_str, ["ewma_edge_below_hurdle"]

    live_inst_edge = (
        (float(floating_apr) - float(entry_fixed_apr))
        if best_side == "long_yu"
        else (float(entry_fixed_apr) - float(floating_apr))
    )

    rt_cost_frac = rt_cost_bps / 1e4
    carry_apr = best_edge
    if net_entry_guard:
        carry_apr = min(best_edge, live_inst_edge) - _settlement_apr(mkt.get("settle_fee_apr_pct"), is_spread_mkt, cfg)
    expected_net_spread_apr_frac = carry_apr / 100.0
    min_payback_hours = (rt_cost_frac / expected_net_spread_apr_frac) * HOURS_PER_YEAR if expected_net_spread_apr_frac > 1e-9 else math.inf
    breakeven_days = min_payback_hours / 24.0
    gross_locked_roe_apr_pct = best_edge / max(eff_mr, 1e-6)
    spread_abs = (
        min(abs(float(entry_fixed_apr) - floating_apr), abs(float(entry_fixed_apr) - ref_float))
    )

    # Evaluate all post-quote gates without early return to preserve exact first-hit AND full co-failure mask.
    failures: list[tuple[str, str]] = []
    if live_inst_edge <= 0.0 or live_inst_edge < min_edge_for_venue:
        failures.append(
            (
                "live_edge_below_hurdle",
                f"live_edge={live_inst_edge:+.2f}%<min={min_edge_for_venue:.2f}%",
            )
        )
    if net_entry_guard and carry_apr <= 0.0:
        failures.append(("nonpositive_net_carry", f"after_settlement_fee={carry_apr:.2f}%"))
    if cfg.max_payback_ttm_share > 0.0:
        req_mult = 1.0 / float(cfg.max_payback_ttm_share)
        term_expected_carry_frac = expected_net_spread_apr_frac * (hours_to_maturity / HOURS_PER_YEAR)
        if (
            term_expected_carry_frac < req_mult * rt_cost_frac
            or min_payback_hours > float(cfg.max_payback_ttm_share) * hours_to_maturity
            or round(min_payback_hours, 2) > float(cfg.max_payback_ttm_share) * round(hours_to_maturity, 2)
        ):
            failures.append(
                (
                    "ttm_payback_exceeds_maturity",
                    f"payback={min_payback_hours:.1f}h>{cfg.max_payback_ttm_share * hours_to_maturity:.1f}h(ttm={hours_to_maturity:.1f}h)",
                )
            )
    if cfg.min_locked_roe_excess_over_tier0_pct > 0.0:
        roe_hurdle_apr = float(tier0_apr_pct) + float(cfg.min_locked_roe_excess_over_tier0_pct)
        admission_roe = net_locked_roe(
            spread_apr_pct=carry_apr, cost_bps=rt_cost_bps, horizon_hours=hours_to_maturity, margin_fraction=eff_mr
        ) if net_entry_guard else gross_locked_roe_apr_pct
        if admission_roe + 1e-9 < roe_hurdle_apr:
            failures.append(
                (
                    "locked_roe_below_tier0_hurdle",
                    f"roe={admission_roe:.2f}%<tier0+{cfg.min_locked_roe_excess_over_tier0_pct:.1f}%({roe_hurdle_apr:.2f}%)",
                )
            )
    if best_edge < eff_hurdle:
        failures.append(("ewma_edge_below_hurdle", f"edge={best_edge:+.2f}%<hurdle={eff_hurdle:.2f}%"))
    if cfg.min_abs_fixed_apr_pct > 0.0 and abs(float(entry_fixed_apr)) < cfg.min_abs_fixed_apr_pct:
        failures.append(("fixed_apr_below_min", f"|fixed|={abs(float(entry_fixed_apr)):.2f}%<{cfg.min_abs_fixed_apr_pct:.2f}%"))
    if cfg.min_spread_apr_pct > 0.0 and spread_abs < cfg.min_spread_apr_pct:
        failures.append(("spread_below_min", f"spread={spread_abs:.2f}%<{cfg.min_spread_apr_pct:.2f}%"))
    if cfg.max_breakeven_ttm_ratio > 0.0 and breakeven_days > cfg.max_breakeven_ttm_ratio * days:
        failures.append(
            (
                "ttm_payback_exceeds_maturity",
                f"breakeven={breakeven_days:.2f}d>{cfg.max_breakeven_ttm_ratio * days:.2f}d",
            )
        )

    if failures:
        first_r, first_d = failures[0]
        return None, first_r, first_d, [r for r, _ in failures]

    return (
        {
            "market_id": str(mkt.get("market_id") or mkt.get("symbol") or mkt.get("name")),
            "name": str(mkt.get("name") or ""),
            "symbol": str(mkt.get("symbol") or ""),
            "underlying": str(mkt.get("underlying") or ""),
            "side": best_side,
            "entry_fixed_apr_pct": float(entry_fixed_apr),
            "floating_apr_pct": floating_apr,
            "ewma_floating_apr_pct": round(ref_float, 4),
            "mark_apr_pct": as_float(mkt.get("mark_apr_pct"), floating_apr),
            "days_to_maturity": days,
            "hours_to_maturity": round(hours_to_maturity, 2),
            "min_payback_hours_at_entry": round(min_payback_hours, 2),
            "gross_locked_roe_apr_pct": round(gross_locked_roe_apr_pct, 2),
            "edge_apr_pct": round(best_edge, 4),
            "spread_abs_apr_pct": round(spread_abs, 4),
            "breakeven_days": round(breakeven_days, 3),
            "hurdle_apr_pct": hurdle,
            "collateral_symbol": str(mkt.get("collateral_symbol") or "USDT0"),
            "est_margin_ratio": round(eff_mr, 4),
            "safe_margin_ratio": opt_finite_float(mkt.get("safe_margin_ratio")),
            "k_im": opt_finite_float(mkt.get("k_im")),
            "margin_floor_pct": opt_finite_float(mkt.get("margin_floor_pct")),
            "t_thresh_days": opt_finite_float(mkt.get("t_thresh_days")),
            "taker_fee_bps": opt_finite_float(mkt.get("taker_fee_bps")),
            "settle_fee_apr_pct": opt_finite_float(mkt.get("settle_fee_apr_pct")),
            "l2_half_spread_apr_pct": opt_finite_float(mkt.get("l2_half_spread_apr_pct")),
            "max_leverage": opt_finite_float(mkt.get("max_leverage")),
            "venue": venue or ("hyperliquid" if bool(mkt.get("is_hyperliquid", False)) else ""),
            "is_spread_market": is_spread_mkt,
            "floating_reference_source": ref_source,
            "maturity_ts": as_int(mkt.get("maturity_ts"), 0),
            "ewma_7d_floating_apr_pct": opt_finite_float(mkt.get("ewma_7d_floating_apr_pct")),
            "used_l2_vwap_entry": used_l2_vwap_entry,
        },
        None,
        "",
        [],
    )


def _evaluate_candidate_with_reason(
    mkt: dict[str, Any],
    cfg: BorosPaperConfig,
    *,
    ewma_floating_apr_pct: float | None = None,
    tier0_apr_pct: float = 10.42,
) -> tuple[dict[str, Any] | None, str | None, str]:
    cand, rsn, det, _ = _evaluate_candidate_full(
        mkt,
        cfg,
        ewma_floating_apr_pct=ewma_floating_apr_pct,
        tier0_apr_pct=tier0_apr_pct,
    )
    return cand, rsn, det


def _evaluate_candidate(
    mkt: dict[str, Any],
    cfg: BorosPaperConfig,
    *,
    ewma_floating_apr_pct: float | None = None,
    tier0_apr_pct: float = 10.42,
) -> dict[str, Any] | None:
    cand, _, _ = _evaluate_candidate_with_reason(
        mkt,
        cfg,
        ewma_floating_apr_pct=ewma_floating_apr_pct,
        tier0_apr_pct=tier0_apr_pct,
    )
    return cand


def _update_collateral_and_dd(state: dict[str, Any]) -> None:
    positions = state.get("positions") or {}
    equity = as_float(state.get("equity_usd"), 0.0)
    collateral_used = sum(max(0.0, as_float(p.get("collateral_posted_usd"))) for p in positions.values())
    gross_notional = sum(max(0.0, as_float(p.get("notional_usd"))) for p in positions.values())
    state["collateral_used_usd"] = round(collateral_used, 4)
    state["free_collateral_usd"] = round(max(0.0, equity - collateral_used), 4)
    state["gross_notional_usd"] = round(gross_notional, 2)
    state["gross_leverage"] = round(gross_notional / max(equity, 1.0), 4)

    hwm = max(as_float(state.get("hwm_equity_usd"), equity), equity)
    state["hwm_equity_usd"] = round(hwm, 4)
    cur_dd = max(0.0, (hwm - equity) / hwm * 100.0) if hwm > 0.0 else 0.0
    state["current_dd_pct"] = round(cur_dd, 4)
    state["max_dd_pct"] = round(max(as_float(state.get("max_dd_pct")), cur_dd), 4)


@serialized_tick
def run_boros_paper_tick(
    *,
    state_dir: Path,
    cfg: BorosPaperConfig = BorosPaperConfig(),
    now_ms: int | None = None,
    snapshot: BorosScannerSnapshot | dict[str, Any] | None = None,
    snapshot_path: Path | None = None,
    data_root: Path | None = None,
    exit_only: bool = False,
    net_entry_guard: bool = False,
) -> dict[str, Any]:
    """Run one idempotent Pendle Boros YU paper tick and update the ledger."""
    now_f = opt_finite_float(now_ms)
    ts_ms = int(now_f if now_f is not None else time.time() * 1000)
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
    state = _load_or_init_state(state_path, cfg)

    prev_ms = as_int(state.get("last_tick_ms"), 0)
    last_clamped_ms = as_int(state.get("last_clamped_ms"), 0)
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
                "tick_mtm_usd": 0.0,
                "tick_reserve_yield_usd": 0.0,
                "tick_idle_yield_usd": 0.0,
                "tick_costs_usd": 0.0,
                "tick_net_pnl_usd": 0.0,
                "opened_count": 0,
                "closed_count": 0,
                "nav_guard_triggered": bool(state.get("nav_guard_triggered", False)),
            },
            "state": state,
            "summary": summary,
            "trades": [],
        }

    exit_only = stop_entries(state, state_dir, ts_ms) or exit_only
    eff_data_root = data_root if data_root is not None else state_dir.parent
    live_tier0_apr, _live_hlp_apr, _live_bench = resolve_live_reserve_benchmark_apr(eff_data_root)
    tier0_hurdle_apr_pct = float(live_tier0_apr if cfg.reserve_tier0_apr_pct is None else cfg.reserve_tier0_apr_pct)

    snap_obs_ms, markets = _load_snapshot(snapshot, snapshot_path, state_dir)
    prev_snap_obs_ms = as_int(state.get("snapshot_observed_at_ms"), 0)
    snapshot_stale = (
        cfg.max_snapshot_age_hours > 0.0
        and snap_obs_ms > 0
        and (ts_ms - snap_obs_ms) > float(cfg.max_snapshot_age_hours) * 3_600_000.0
    )
    snapshot_frozen = snap_obs_ms > 0 and (
        snapshot_stale
        or (prev_snap_obs_ms > 0 and snap_obs_ms <= prev_snap_obs_ms)
        or (prev_ms > 0 and snap_obs_ms <= prev_ms)
    )
    mkt_by_id = {str(m.get("market_id") or m.get("symbol") or m.get("name")): m for m in markets}

    dt_cap_h = 168.0 if state.get("nav_guard_pending_ms") else 24.0
    dt_hours = max(0.0, min(dt_cap_h, (ts_ms - prev_ms) / 3_600_000.0)) if prev_ms > 0 else 0.0

    positions: dict[str, dict[str, Any]] = state.get("positions") or {}
    positions_backup = {k: dict(v) for k, v in positions.items()}
    ewma_map: dict[str, dict[str, Any]] = {
        k: dict(v) for k, v in (state.get("floating_ewma_by_market") or {}).items() if isinstance(v, dict)
    }
    ewma_backup = {k: dict(v) for k, v in ewma_map.items()}
    tau_ewma_h = max(1.0, float(cfg.floating_ewma_tau_hours))
    for mk_id, mkt_row in mkt_by_id.items():
        is_spread_row = _is_spread_market_row(mkt_row)
        flt_opt = _resolve_live_floating_apr(mkt_row, is_spread_mkt=is_spread_row)
        ext_ewma = _extract_external_ewma_float(
            mkt_row,
            is_spread_row=is_spread_row,
            prefer_14d=cfg.prefer_ewma_14d,
        )
        if flt_opt is None and ext_ewma is None:
            continue
        prev_ew = ewma_map.get(mk_id)
        if ext_ewma is not None:
            ewma_map[mk_id] = {
                "val": round(ext_ewma, 4),
                "last_ms": ts_ms,
                "samples": max(2, as_int((prev_ew or {}).get("samples"), 2)),
                "source": "external",
            }
        else:
            # Self-heal legacy non-HL entries that were previously overwritten with HL's hl_ewma_72h_floating_apr_pct.
            mkt_venue_ew = _resolve_boros_venue(mkt_row)
            stale_hl_ew = opt_finite_float(mkt_row.get("hl_ewma_72h_floating_apr_pct"))
            prev_val_ew = opt_finite_float(prev_ew.get("val")) if isinstance(prev_ew, dict) else None
            was_hl_contaminated = (
                (not is_spread_row)
                and mkt_venue_ew not in {"", "hyperliquid"}
                and isinstance(prev_ew, dict)
                and str(prev_ew.get("source") or "") != "internal"
                and prev_val_ew is not None
                and stale_hl_ew is not None
                and abs(prev_val_ew - stale_hl_ew) <= 1e-3
                and flt_opt is not None
            )
            if was_hl_contaminated or not isinstance(prev_ew, dict) or prev_val_ew is None:
                ewma_map[mk_id] = {
                    "val": round(float(flt_opt), 4),  # type: ignore[arg-type]
                    "last_ms": ts_ms,
                    "samples": 1,
                    "source": "internal",
                }
            else:
                last_ew_ms = as_int(prev_ew.get("last_ms"), 0)
                dt_ew_h = max(0.0, (ts_ms - last_ew_ms) / 3_600_000.0) if last_ew_ms > 0 else dt_hours
                if dt_ew_h > 0.0 and flt_opt is not None:
                    alpha_ew = 1.0 - math.exp(-dt_ew_h / tau_ewma_h)
                    new_ew = alpha_ew * flt_opt + (1.0 - alpha_ew) * as_float(prev_ew.get("val"), flt_opt)
                    ewma_map[mk_id] = {
                        "val": round(new_ew, 4),
                        "last_ms": ts_ms,
                        "samples": as_int(prev_ew.get("samples"), 1) + 1,
                        "source": "internal",
                    }

    prev_equity = as_float(state.get("equity_usd"), cfg.starting_capital_usd)
    locked_before_trades = sum(max(0.0, as_float(p.get("collateral_posted_usd"))) for p in positions.values())
    idle_accrual = accrue_idle_cash_reserve_yield(
        state,
        now_ms=ts_ms,
        locked_capital_usd=locked_before_trades,
        equity_usd=prev_equity,
        reserve_apr_pct=cfg.idle_cash_lending_apr_pct,
        data_root=eff_data_root,
        has_open_positions=bool(positions),
        margin_buffer_share=cfg.margin_buffer_share,
        dt_cap_hours=dt_cap_h,
        prev_tick_ms=prev_ms,
        enabled=cfg.enable_idle_cash_sweep,
    )
    tick_reserve_yield_usd = float(idle_accrual["tick_reserve_yield_usd"])

    tick_funding_usd = 0.0
    tick_mtm_usd = 0.0
    tick_costs_usd = 0.0
    trade_rows: list[dict[str, Any]] = []
    admission = CarryAdmission(state, cfg.to_dict(), ts_ms) if net_entry_guard else None
    closed_this_tick: set[str] = set()
    closed_symbols_this_tick: set[str] = set()

    # 1. Accrue fixed-vs-floating carry & implied-APR MTM on open YU positions
    for mid, pos in list(positions.items()):
        notional = as_float(pos.get("notional_usd"), cfg.slot_notional_usd)
        side = str(pos.get("side") or "long_yu")
        side_sign = 1.0 if side == "long_yu" else -1.0
        entry_fixed = as_float(pos.get("entry_fixed_apr_pct"))
        mkt = mkt_by_id.get(mid)

        prev_rem_days = max(0.0, as_float(pos.get("days_to_maturity")))
        accrual_hours = min(dt_hours, prev_rem_days * 24.0) if dt_hours > 0.0 else 0.0
        if mkt is None:
            pos["missing_ticks"] = as_int(pos.get("missing_ticks"), 0) + 1
            live_float = as_float(pos.get("last_floating_apr_pct"), entry_fixed)
            live_mark = as_float(pos.get("last_mark_apr_pct"), entry_fixed)
            rem_days = max(0.0, prev_rem_days - (dt_hours / 24.0))
        else:
            pos["missing_ticks"] = 0
            is_spread_pos = is_boros_spread_market_meta(
                explicit_flag=(mkt.get("is_spread_market") if "is_spread_market" in mkt else pos.get("is_spread_market")),
                name=mkt.get("name") or pos.get("name"),
                symbol=mkt.get("symbol") or pos.get("symbol"),
            )
            resolved_flt = _resolve_live_floating_apr(mkt, is_spread_mkt=is_spread_pos)
            live_float = resolved_flt if resolved_flt is not None else entry_fixed
            pos["is_spread_market"] = is_spread_pos
            if mkt.get("floating_reference_source"):
                pos["floating_reference_source"] = str(mkt["floating_reference_source"])
            for live_k in ("l2_half_spread_apr_pct", "taker_fee_bps", "settle_fee_apr_pct"):
                live_v = opt_finite_float(mkt.get(live_k))
                if live_v is not None:
                    pos[live_k] = live_v
            live_mark = as_float(mkt.get("mark_apr_pct"), live_float)
            if snapshot_frozen:
                rem_days = max(0.0, prev_rem_days - (dt_hours / 24.0))
            else:
                rem_days = max(0.0, as_float(mkt.get("days_to_maturity"), prev_rem_days - dt_hours / 24.0))

        carry_apr = side_sign * (live_float - entry_fixed)
        fund_pnl = notional * (carry_apr / 100.0) * (accrual_hours / HOURS_PER_YEAR) if accrual_hours > 0 else 0.0
        settle_fee_apr = _settlement_apr(pos.get("settle_fee_apr_pct"), bool(pos.get("is_spread_market")), cfg)
        settle_fee_step = notional * (settle_fee_apr / 100.0) * (max(0.0, accrual_hours) / HOURS_PER_YEAR)
        if settle_fee_step > 0.0:
            pos["cum_settle_fee_usd"] = round(as_float(pos.get("cum_settle_fee_usd")) + settle_fee_step, 4)
            pos["cum_cost_usd"] = round(as_float(pos.get("cum_cost_usd")) + settle_fee_step, 4)
            tick_costs_usd += settle_fee_step
        ew_rec = ewma_map.get(mid)
        ewma_float = (
            as_float(ew_rec.get("val"), as_float(pos.get("ewma_floating_apr_pct"), live_float))
            if isinstance(ew_rec, dict)
            else as_float(pos.get("ewma_floating_apr_pct"), live_float)
        )
        prev_bleed_bps = max(0.0, as_float(pos.get("cum_neg_bleed_bps"), 0.0))
        if accrual_hours > 0.0:
            carry_step_bps = (carry_apr / 100.0) * (accrual_hours / HOURS_PER_YEAR) * 1e4
            cur_bleed_bps = max(0.0, prev_bleed_bps - carry_step_bps)
        else:
            cur_bleed_bps = prev_bleed_bps

        prev_mtm = as_float(pos.get("mtm_value_usd"), 0.0)
        new_mtm = compute_implied_apr_mtm_usd(side, entry_fixed, live_mark, rem_days, notional)
        mtm_delta = new_mtm - prev_mtm

        pos["days_to_maturity"] = round(rem_days, 3)
        pos["hours_to_maturity"] = round(rem_days * 24.0, 2)
        pos["last_floating_apr_pct"] = round(live_float, 4)
        pos["ewma_floating_apr_pct"] = round(ewma_float, 4)
        pos["live_spread_apr_pct"] = round(side_sign * (ewma_float - entry_fixed), 4)
        pos["spread_apr_pct"] = pos["live_spread_apr_pct"]
        pos["cum_neg_bleed_bps"] = round(cur_bleed_bps, 4)
        pos["last_mark_apr_pct"] = round(live_mark, 4)
        pos["mtm_value_usd"] = round(new_mtm, 4)
        pos["hours_held"] = round(as_float(pos.get("hours_held")) + accrual_hours, 2)
        pos["cum_funding_usd"] = round(as_float(pos.get("cum_funding_usd")) + fund_pnl, 4)
        pos["net_pnl_usd"] = round(as_float(pos.get("cum_funding_usd")) + new_mtm - as_float(pos.get("cum_cost_usd")), 4)

        if cfg.enable_ttm_margin_recycling and notional > 0.0:
            fresh_market = mkt if 0 < snap_obs_ms <= ts_ms and not snapshot_frozen else None
            recycled_collat = round(notional * _recycled_margin_ratio(pos, fresh_market, cfg), 4)
            pos["collateral_posted_usd"] = recycled_collat
            pos["margin_locked_usd"] = recycled_collat

        tick_funding_usd += fund_pnl
        tick_mtm_usd += mtm_delta

    # 1b. Bounded NAV Sanity Guard
    raw_tick_pnl = tick_funding_usd + tick_mtm_usd + tick_reserve_yield_usd - tick_costs_usd
    raw_ret_pct = (raw_tick_pnl / prev_equity * 100.0) if prev_equity > 0 else 0.0
    pending_ms_f = opt_finite_float(state.get("nav_guard_pending_ms"))
    nav_guard_pending: int | None = int(pending_ms_f) if (pending_ms_f is not None and pending_ms_f != 0.0) else None
    nav_guard_pending_ret: float | None = opt_finite_float(state.get("nav_guard_pending_ret_pct"))
    jump_exceeded = (
        prev_ms > 0
        and prev_equity > 0
        and (
            (not math.isfinite(raw_ret_pct))
            or (cfg.max_tick_nav_jump_pct > 0.0 and abs(raw_ret_pct) > cfg.max_tick_nav_jump_pct)
        )
    )
    nav_guard_triggered = False
    nav_guard_reason = ""
    if jump_exceeded and nav_guard_pending is not None and ts_ms - nav_guard_pending >= NAV_GUARD_CONFIRM_MS:
        confirmed = math.isfinite(raw_ret_pct) and (
            nav_guard_pending_ret is None
            or (
                (raw_ret_pct * nav_guard_pending_ret) > 0.0
                and abs(raw_ret_pct - nav_guard_pending_ret)
                <= max(cfg.max_tick_nav_jump_pct, 0.5 * abs(nav_guard_pending_ret))
            )
        )
        if confirmed:
            nav_guard_reason = f"Tick NAV jump {raw_ret_pct:+.2f}% persisted >=1h; accepted"
            nav_guard_pending = None
            nav_guard_pending_ret = None
        else:
            nav_guard_triggered = True
            nav_guard_reason = (
                "Tick NAV jump non-finite; clamped"
                if not math.isfinite(raw_ret_pct)
                else f"NAV jump {raw_ret_pct:+.2f}% reversed vs pending {nav_guard_pending_ret:+.2f}%; clamped"
            )
            nav_guard_pending = ts_ms
            nav_guard_pending_ret = round(raw_ret_pct, 4) if math.isfinite(raw_ret_pct) else None
    elif jump_exceeded:
        nav_guard_triggered = True
        if nav_guard_pending is None:
            nav_guard_pending = ts_ms
            nav_guard_pending_ret = round(raw_ret_pct, 4) if math.isfinite(raw_ret_pct) else None
        nav_guard_reason = (
            "Tick NAV jump non-finite; clamped"
            if not math.isfinite(raw_ret_pct)
            else f"Tick NAV jump {raw_ret_pct:+.2f}% exceeds +/-{cfg.max_tick_nav_jump_pct:.1f}% guard; clamped"
        )
    else:
        nav_guard_pending = None
        nav_guard_pending_ret = None

    if nav_guard_triggered:
        positions = positions_backup
        ewma_map = ewma_backup
        tick_funding_usd = 0.0
        tick_mtm_usd = 0.0
        tick_reserve_yield_usd = 0.0
        tick_costs_usd = 0.0
        state["nav_guard_triggers"] = as_int(state.get("nav_guard_triggers"), 0) + 1

    # 2. Exits (maturity settlement, missing quote expiry, or edge inversion with 12h hysteresis)
    eff_inv_hysteresis_h = (
        max(0.0, float(cfg.exit_inversion_hysteresis_hours))
        if cfg.exit_inversion_hysteresis_hours is not None
        else (12.0 if cfg.use_term_ewma_exit_reference else 0.0)
    )
    if not nav_guard_triggered:
        for mid, pos in list(positions.items()):
            pos_notional = as_float(pos.get("notional_usd"), cfg.slot_notional_usd)
            rem_days = as_float(pos.get("days_to_maturity"))
            live_mkt_exit = mkt_by_id.get(mid)
            exit_cost_mkt: dict[str, Any] = dict(pos)
            if isinstance(live_mkt_exit, dict):
                for cost_k in ("l2_half_spread_apr_pct", "taker_fee_bps", "settle_fee_apr_pct", "collateral_symbol"):
                    if live_mkt_exit.get(cost_k) is not None:
                        exit_cost_mkt[cost_k] = live_mkt_exit[cost_k]
            _, _, pos_exit_cost_bps, _, _ = _effective_boros_cost_bps(
                rem_days, cfg, mkt=exit_cost_mkt, total_notional_usd=pos_notional
            )
            # At maturity settlement, Boros book/taker exit fees are waived, while coin-margined
            # collateral delta hedges still incur their closing trading fee leg.
            maturity_exit_bps = _coin_margin_hedge_leg_bps(pos, cfg)
            eff_close_exit_bps = maturity_exit_bps if rem_days <= 0.0 else pos_exit_cost_bps
            side = str(pos.get("side") or "long_yu")
            side_sign = 1.0 if side == "long_yu" else -1.0
            entry_fixed = as_float(pos.get("entry_fixed_apr_pct"))
            live_float = as_float(pos.get("last_floating_apr_pct"), entry_fixed)
            ref_float = (
                as_float(pos.get("ewma_floating_apr_pct"), live_float)
                if cfg.use_term_ewma_exit_reference
                else live_float
            )
            live_edge = side_sign * (ref_float - entry_fixed)
            est_boros_pb_h = max(0.0, as_float(pos.get("min_payback_hours_at_entry"), 0.0))
            boros_payback_min_hold_h = (
                min(72.0, float(cfg.min_payback_hold_mult) * est_boros_pb_h)
                if (cfg.min_payback_hold_mult > 0.0 and est_boros_pb_h > 0.0)
                else 0.0
            )
            eff_min_hold_h = max(float(cfg.min_hold_hours_before_exit), boros_payback_min_hold_h)
            held_ok = as_float(pos.get("hours_held")) >= eff_min_hold_h
            bleed_ok = (
                cfg.min_cum_neg_bleed_bps_for_exit <= 0.0
                or as_float(pos.get("cum_neg_bleed_bps")) >= cfg.min_cum_neg_bleed_bps_for_exit
            )
            expected_neg_carry_bps = (abs(live_edge) * (rem_days / 365.0) * 100.0) if live_edge < 0.0 else 0.0
            exit_beats_cost_ok = (not cfg.require_exit_beats_cost) or (expected_neg_carry_bps > pos_exit_cost_bps)

            reason: str | None = None
            notional_pos = as_float(pos.get("notional_usd"), cfg.slot_notional_usd)
            est_exit_cost_usd = notional_pos * eff_close_exit_bps * 1e-4
            collat_pos = max(1.0, as_float(pos.get("collateral_posted_usd"), notional_pos * _effective_market_margin_ratio(pos, cfg)))
            eff_margin_ratio = max(0.01, collat_pos / max(notional_pos, 1.0))
            live_mark = as_float(pos.get("last_mark_apr_pct"), entry_fixed)
            hours_held_pos = as_float(pos.get("hours_held"), 0.0)

            if rem_days <= 0.0:
                reason = "maturity_settlement"
            elif as_int(pos.get("missing_ticks"), 0) >= cfg.max_missing_ticks:
                reason = "missing_quote"
            elif cfg.hold_to_maturity and cfg.htm_catastrophic_stop_nav_pct > 0.0:
                cat_stop_usd = (float(cfg.htm_catastrophic_stop_nav_pct) / 100.0) * max(
                    as_float(state.get("starting_capital_usd"), cfg.starting_capital_usd), 1.0
                )
                if as_float(pos.get("net_pnl_usd"), 0.0) < -cat_stop_usd:
                    reason = f"catastrophic_htm_stop({as_float(pos.get('net_pnl_usd'), 0.0):.2f}<-{cat_stop_usd:.2f})"

            # Roll-Down / Implied-APR Mean-Reversion Take-Profit Exit (active even when hold_to_maturity=True):
            # When implied fixed APR compresses in our favor, harvest MTM + carry if realized IRR is high
            # or remaining forward ROE on locked collateral fell below Tier-0 + buffer.
            if reason is None and cfg.enable_roll_down_exit and rem_days > 0.0 and hours_held_pos >= cfg.roll_down_min_hold_hours:
                implied_fav_move = side_sign * (live_mark - entry_fixed)
                realized_if_closed = (
                    as_float(pos.get("cum_funding_usd"))
                    + as_float(pos.get("mtm_value_usd"))
                    - as_float(pos.get("cum_cost_usd"))
                    - est_exit_cost_usd
                )
                realized_irr_pct = (realized_if_closed / collat_pos) * (HOURS_PER_YEAR / max(hours_held_pos, 1.0)) * 100.0
                remaining_edge_from_mark = side_sign * (ref_float - live_mark)
                remaining_roe_pct = remaining_edge_from_mark / eff_margin_ratio
                if (
                    implied_fav_move >= cfg.roll_down_min_implied_move_apr_pct
                    and realized_if_closed > max(0.0, cfg.roll_down_min_exit_cost_mult) * est_exit_cost_usd
                    and (
                        realized_irr_pct >= cfg.roll_down_target_irr_pct
                        or remaining_roe_pct < (tier0_hurdle_apr_pct + cfg.roll_down_remaining_roe_buffer_pct)
                    )
                ):
                    reason = f"roll_down_take_profit(irr={realized_irr_pct:.1f}%,mark={live_mark:.2f}%)"

            # Underwater Legacy Position Exit:
            # Frees collateral trapped in pre-hurdle or inverted positions whose remaining forward ROE
            # (relative to liquidating now, accounting for MTM decay to zero at maturity) trails live
            # Tier-0 lending by more than underwater_legacy_exit_gap_apr_pct and outweighs exit cost.
            if reason is None and cfg.enable_underwater_legacy_exit and rem_days >= 3.0:
                min_uw_hold_h = (
                    min(24.0, max(12.0, float(cfg.min_hold_hours_before_exit)))
                    if float(cfg.min_hold_hours_before_exit) > 0.0
                    else 24.0
                )
                forward_edge_from_mark = side_sign * (ref_float - live_mark)
                rem_locked_roe_pct = forward_edge_from_mark / eff_margin_ratio
                opp_shortfall_usd = collat_pos * max(0.0, (tier0_hurdle_apr_pct - rem_locked_roe_pct) / 100.0) * (rem_days / 365.0)
                edge_gate_ok = (forward_edge_from_mark <= 0.0) if cfg.underwater_require_nonpositive_edge else True
                is_underwater = (
                    rem_locked_roe_pct < (tier0_hurdle_apr_pct - cfg.underwater_legacy_exit_gap_apr_pct)
                    and edge_gate_ok
                    and opp_shortfall_usd > max(1.0, cfg.underwater_exit_cost_mult) * max(est_exit_cost_usd, 0.01)
                )
                eff_min_uw_hold_h = min(min_uw_hold_h, 12.0) if rem_locked_roe_pct < 0.0 else min_uw_hold_h
                eff_uw_confirm = (
                    min(max(1, int(cfg.exit_confirm_ticks)), 2)
                    if rem_locked_roe_pct < 0.0
                    else max(1, int(cfg.exit_confirm_ticks))
                )
                if is_underwater and hours_held_pos >= eff_min_uw_hold_h:
                    pos["underwater_roe_streak"] = as_int(pos.get("underwater_roe_streak"), 0) + 1
                    if pos["underwater_roe_streak"] >= eff_uw_confirm:
                        reason = f"underwater_roe_below_tier0({rem_locked_roe_pct:+.1f}%<{tier0_hurdle_apr_pct:.1f}%)"
                else:
                    pos["underwater_roe_streak"] = 0

            if reason is None and not cfg.hold_to_maturity:
                if rem_days <= cfg.exit_days_to_maturity:
                    reason = "near_maturity_exit"
                elif live_edge < cfg.exit_edge_apr_pct:
                    inv_since = as_int(pos.get("edge_inverted_since_ms"), 0)
                    if inv_since <= 0:
                        inv_since = ts_ms
                        pos["edge_inverted_since_ms"] = ts_ms
                    inv_hours = max(0.0, (ts_ms - inv_since) / 3_600_000.0)
                    pos["edge_inverted_hours"] = round(inv_hours, 4)
                    pos["low_edge_streak"] = as_int(pos.get("low_edge_streak"), 0) + 1
                    hyst_ok = inv_hours + 1e-6 >= eff_inv_hysteresis_h
                    if (
                        pos["low_edge_streak"] >= max(1, int(cfg.exit_confirm_ticks))
                        and hyst_ok
                        and held_ok
                        and bleed_ok
                        and exit_beats_cost_ok
                    ):
                        reason = f"edge_inverted({live_edge:+.2f}%)"
                else:
                    pos["low_edge_streak"] = 0
                    pos["edge_inverted_since_ms"] = None
                    pos["edge_inverted_hours"] = 0.0
            elif reason is None:
                pos["low_edge_streak"] = 0
                pos["edge_inverted_since_ms"] = None
                pos["edge_inverted_hours"] = 0.0

            if reason is not None:
                notional = as_float(pos.get("notional_usd"), cfg.slot_notional_usd)
                exit_cost = notional * eff_close_exit_bps * 1e-4
                tick_costs_usd += exit_cost
                final_net = (
                    as_float(pos.get("cum_funding_usd"))
                    + as_float(pos.get("mtm_value_usd"))
                    - as_float(pos.get("cum_cost_usd"))
                    - exit_cost
                )
                prev_closed_b = as_int(state.get("closed_trades_count"), 0)
                state["closed_trades_count"] = prev_closed_b + 1
                if prev_closed_b == 0 or state.get("payback_achieved_count") is not None:
                    state["payback_achieved_count"] = as_int(state.get("payback_achieved_count"), 0) + (
                        1 if final_net > 0.0 else 0
                    )
                from hl_quant.hl_telemetry_diagnostics import (
                    append_trade_timeline_snapshot,
                    make_trade_id,
                    persist_closed_trade_timeline,
                )

                b_opened_ms = as_int(pos.get("opened_ms"), 0)
                b_trade_id = str(pos.get("trade_id") or "").strip() or make_trade_id(
                    "boros_paper",
                    str(pos.get("symbol") or mid),
                    b_opened_ms or None,
                    fallback_ts_ms=ts_ms,
                    qualifier=str(mid),
                )
                append_trade_timeline_snapshot(
                    pos,
                    ts_ms=ts_ms,
                    spot_1h_apr=opt_finite_float(pos.get("last_floating_apr_pct")),
                    ewma_24h_apr=opt_finite_float(pos.get("ewma_floating_apr_pct")),
                    fixed_yu_apr=entry_fixed,
                    cum_funding_usd=as_float(pos.get("cum_funding_usd")),
                    cum_fees_usd=as_float(pos.get("cum_cost_usd")) + exit_cost,
                    net_pnl_usd=final_net,
                    event=f"exit:{reason}",
                )
                persist_closed_trade_timeline(
                    state_dir,
                    trade_id=b_trade_id,
                    strategy_id="boros_paper",
                    pair=str(pos.get("symbol") or mid),
                    snapshots=list(pos.get("timeline_snapshots") or []),
                    saved_at_ms=ts_ms,
                )
                entry_edge_for_row = opt_finite_float(pos.get("entry_edge_apr_pct"))
                if entry_edge_for_row is None:
                    entry_edge_for_row = opt_finite_float(pos.get("spread_apr_pct"))
                entry_ttm_h = opt_finite_float(pos.get("hours_to_maturity_at_entry"))
                if entry_ttm_h is None and opt_finite_float(pos.get("entry_days_to_maturity")) is not None:
                    entry_ttm_h = round(as_float(pos.get("entry_days_to_maturity")) * 24.0, 2)
                trade_rows.append(
                    {
                        "ts_ms": ts_ms,
                        "opened_ms": as_int(pos.get("opened_ms"), 0) or None,
                        "trade_id": b_trade_id,
                        "action": "CLOSE",
                        "market_id": mid,
                        "venue": _resolve_boros_venue(pos),
                        "symbol": pos.get("symbol", ""),
                        "side": side,
                        "notional_usd": notional,
                        "entry_fixed_apr_pct": entry_fixed,
                        "entry_edge_apr_pct": entry_edge_for_row,
                        "entry_spread_apr_pct": entry_edge_for_row,
                        "min_payback_hours_at_entry": opt_finite_float(pos.get("min_payback_hours_at_entry")),
                        "exit_mark_apr_pct": as_float(pos.get("last_mark_apr_pct"), 0.0),
                        "days_to_maturity": rem_days,
                        "hours_to_maturity_at_entry": entry_ttm_h,
                        "capital_lock_multiplier": as_float(pos.get("capital_lock_multiplier"), eff_margin_ratio),
                        "funding_pnl_usd": round(as_float(pos.get("cum_funding_usd")), 4),
                        "basis_pnl_usd": round(as_float(pos.get("mtm_value_usd")), 4),
                        "settle_fee_usd": round(as_float(pos.get("cum_settle_fee_usd")), 4),
                        "cost_usd": round(exit_cost, 4),
                        "round_trip_cost_usd": round(as_float(pos.get("cum_cost_usd")) + exit_cost, 4),
                        "hours_held": as_float(pos.get("hours_held"), 0.0),
                        "final_net_pnl_usd": round(final_net, 4),
                        "reason": reason,
                    }
                )
                closed_sym_u = str(pos.get("symbol") or "").strip().upper()
                if closed_sym_u:
                    closed_symbols_this_tick.add(closed_sym_u)
                if admission:
                    admission.close(
                        closed_sym_u or mid, pos, trade_rows[-1],
                        cooldown_hours=min(rem_days * 24, cfg.min_hold_hours_before_exit),
                    )
                positions.pop(mid, None)
                closed_this_tick.add(mid)

    # 3. Entries (gated by is_actionable, days_to_maturity >= 7, 72h EWMA edge, strict TTM payback & Locked ROE)
    opened_count = 0
    if not exit_only and not nav_guard_triggered and len(positions) < cfg.max_slots:
        cands: list[dict[str, Any]] = []
        raw_detail_counts = state.get("boros_gate_rejections_detail")
        if not isinstance(raw_detail_counts, dict):
            raw_detail_counts = {}
            state["boros_gate_rejections_detail"] = raw_detail_counts
        if snapshot_stale:
            age_h = (ts_ms - snap_obs_ms) / 3_600_000.0
            raw_detail_counts["stale_snapshot"] = as_int(raw_detail_counts.get("stale_snapshot"), 0) + 1
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol="ALL",
                venue="boros",
                apr_pct=None,
                reason="stale_snapshot",
                detail=f"age={age_h:.2f}h>{cfg.max_snapshot_age_hours:.2f}h",
            )
        else:
            for mkt in markets:
                mk_id = str(mkt.get("market_id") or mkt.get("symbol") or mkt.get("name"))
                if mk_id in positions or mk_id in closed_this_tick:
                    continue
                state["total_evaluated"] = as_int(state.get("total_evaluated"), 0) + 1
                is_spread_c = _is_spread_market_row(mkt)
                ext_ew_c = _extract_external_ewma_float(
                    mkt,
                    is_spread_row=is_spread_c,
                    prefer_14d=cfg.prefer_ewma_14d,
                )
                ew_rec_c = ewma_map.get(mk_id)
                ew_val_c = (
                    ext_ew_c
                    if ext_ew_c is not None
                    else (
                        opt_finite_float(ew_rec_c.get("val"))
                        if isinstance(ew_rec_c, dict) and as_int(ew_rec_c.get("samples"), 0) >= 2
                        else None
                    )
                )
                cand, rej_reason, rej_detail, failed_gates = _evaluate_candidate_full(
                    mkt,
                    cfg,
                    ewma_floating_apr_pct=ew_val_c,
                    tier0_apr_pct=tier0_hurdle_apr_pct,
                    net_entry_guard=net_entry_guard,
                )
                contract = str(mkt.get("symbol") or "").strip().upper() or mk_id
                if admission and contract in admission.until:
                    failed_gates.append("carry_cooldown")
                    if cand is not None:
                        admission.report["cooldown_rejections"] += 1
                        cand, rej_reason, rej_detail = None, "carry_cooldown", f"until_ms={admission.until[contract]}"
                if cand is not None:
                    cands.append(cand)
                elif rej_reason is not None:
                    raw_detail_counts[rej_reason] = as_int(raw_detail_counts.get(rej_reason), 0) + 1
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=str(mkt.get("symbol") or mkt.get("underlying") or mk_id),
                        venue="boros",
                        apr_pct=opt_finite_float(mkt.get("mark_apr_pct")),
                        reason=rej_reason,
                        detail=rej_detail,
                        failed_gates=failed_gates,
                    )
        # Deduplicate duplicate (venue, underlying, maturity) markets across coin-margined vs USDT0 pools,
        # preferring stable-margined (USDT0) collateral to avoid 4.5 bps collateral delta-hedge drag.
        def _vum_key(item: dict[str, Any]) -> tuple[str, str, int] | None:
            v_k = _resolve_boros_venue(item)
            u_k = str(item.get("underlying") or "").strip().upper()
            m_ts = as_int(item.get("maturity_ts"), 0)
            if v_k and u_k and m_ts > 0:
                m_ts_s = (m_ts // 1_000) if m_ts > 10_000_000_000 else m_ts
                return (v_k, u_k, m_ts_s // 86_400)
            return None

        cands.sort(
            key=lambda c: (
                -c["edge_apr_pct"],
                0 if str(c.get("collateral_symbol") or "").strip().upper() in _BOROS_STABLE_COLLATERALS else 1,
            )
        )
        dedup_cands: list[dict[str, Any]] = []
        best_by_vum: dict[tuple[str, str, int], dict[str, Any]] = {}
        for cand_i in cands:
            vk = _vum_key(cand_i)
            if vk is None:
                dedup_cands.append(cand_i)
                continue
            prev_c = best_by_vum.get(vk)
            if prev_c is None:
                best_by_vum[vk] = cand_i
            else:
                prev_st = str(prev_c.get("collateral_symbol") or "").strip().upper() in _BOROS_STABLE_COLLATERALS
                cur_st = str(cand_i.get("collateral_symbol") or "").strip().upper() in _BOROS_STABLE_COLLATERALS
                # Prefer USDT0 when within 0.25% APR of coin-margined pool (saves 4.5 bps hedge drag)
                if cur_st and not prev_st and cand_i["edge_apr_pct"] >= prev_c["edge_apr_pct"] - 0.25:
                    best_by_vum[vk] = cand_i
        dedup_cands.extend(best_by_vum.values())
        dedup_cands.sort(key=lambda c: -c["edge_apr_pct"])
        cands = dedup_cands

        cur_equity_pre_open = (
            prev_equity
            + tick_funding_usd
            + tick_mtm_usd
            + tick_reserve_yield_usd
            - tick_costs_usd
        )
        collateral_used = sum(max(0.0, as_float(p.get("collateral_posted_usd"))) for p in positions.values())
        free_collateral = max(0.0, cur_equity_pre_open - collateral_used)
        open_symbols = {str(p.get("symbol") or "").strip().upper() for p in positions.values() if p.get("symbol")}
        open_vum_keys = {vk for p in positions.values() if (vk := _vum_key(p)) is not None}
        open_hl_slots = sum(1 for p in positions.values() if _resolve_boros_venue(p) == "hyperliquid")
        open_cex_slots = sum(1 for p in positions.values() if _resolve_boros_venue(p) in _BOROS_SOLO_CEX_VENUES)

        for cand in cands:
            if len(positions) >= cfg.max_slots:
                break
            cand_venue = str(cand.get("venue") or "").strip().lower()
            cand_vk = _vum_key(cand)
            if cand_vk is not None and cand_vk in open_vum_keys:
                continue
            if cfg.max_hl_slots > 0 and cand_venue == "hyperliquid" and open_hl_slots >= cfg.max_hl_slots:
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=str(cand.get("symbol") or cand["market_id"]),
                    venue="boros",
                    apr_pct=cand["edge_apr_pct"],
                    reason="venue_slot_cap",
                    detail=f"hl_slots={open_hl_slots}>={cfg.max_hl_slots}",
                    direction=str(cand.get("side") or ""),
                )
                continue
            if cfg.max_cex_slots > 0 and cand_venue in _BOROS_SOLO_CEX_VENUES and open_cex_slots >= cfg.max_cex_slots:
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=str(cand.get("symbol") or cand["market_id"]),
                    venue="boros",
                    apr_pct=cand["edge_apr_pct"],
                    reason="venue_slot_cap",
                    detail=f"cex_slots={open_cex_slots}>={cfg.max_cex_slots}",
                    direction=str(cand.get("side") or ""),
                )
                continue
            cand_under_u = str(cand.get("underlying") or "").strip().upper()
            eff_slot_notional = float(cfg.slot_notional_usd)
            if cfg.hype_max_slot_notional_usd > 0.0 and cand_under_u == "HYPE":
                eff_slot_notional = min(eff_slot_notional, float(cfg.hype_max_slot_notional_usd))
            cand_mr = _effective_market_margin_ratio(cand, cfg)
            req_collateral = eff_slot_notional * cand_mr
            if free_collateral < req_collateral:
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=str(cand.get("symbol") or cand["market_id"]),
                    venue="boros",
                    apr_pct=cand["edge_apr_pct"],
                    reason="margin_cap",
                    detail=f"free_collateral={free_collateral:.2f}<req={req_collateral:.2f}",
                    direction=str(cand.get("side") or ""),
                )
                continue
            mid = cand["market_id"]
            sym_u = str(cand.get("symbol") or "").strip().upper()
            if mid in positions or mid in closed_this_tick or (sym_u and (sym_u in open_symbols or sym_u in closed_symbols_this_tick)):
                continue
            _, cand_entry_bps, _, _, _ = _effective_boros_cost_bps(
                cand["days_to_maturity"], cfg, mkt=cand, total_notional_usd=eff_slot_notional
            )
            entry_cost = eff_slot_notional * cand_entry_bps * 1e-4
            tick_costs_usd += entry_cost
            free_collateral = max(0.0, free_collateral - req_collateral - entry_cost)
            init_mtm = compute_implied_apr_mtm_usd(
                cand["side"],
                cand["entry_fixed_apr_pct"],
                cand["mark_apr_pct"],
                cand["days_to_maturity"],
                eff_slot_notional,
            )
            tick_mtm_usd += init_mtm
            from hl_quant.hl_telemetry_diagnostics import make_trade_id as _make_boros_trade_id

            open_trade_id = _make_boros_trade_id(
                "boros_paper",
                str(cand.get("symbol") or mid),
                ts_ms,
                fallback_ts_ms=ts_ms,
                qualifier=str(mid),
            )
            positions[mid] = {
                **(admission.open() if admission else {}),
                "market_id": mid,
                "trade_id": open_trade_id,
                "venue": cand_venue,
                "name": cand["name"],
                "symbol": cand["symbol"],
                "underlying": cand["underlying"],
                "side": cand["side"],
                "notional_usd": eff_slot_notional,
                "collateral_posted_usd": round(req_collateral, 4),
                "margin_locked_usd": round(req_collateral, 4),
                "est_margin_ratio": round(cand_mr, 4),
                "safe_margin_ratio": cand.get("safe_margin_ratio"),
                "k_im": cand.get("k_im"),
                "margin_floor_pct": cand.get("margin_floor_pct"),
                "t_thresh_days": cand.get("t_thresh_days"),
                "taker_fee_bps": cand.get("taker_fee_bps"),
                "settle_fee_apr_pct": cand.get("settle_fee_apr_pct"),
                "l2_half_spread_apr_pct": cand.get("l2_half_spread_apr_pct"),
                "max_leverage": cand.get("max_leverage"),
                "collateral_symbol": cand["collateral_symbol"],
                "entry_fixed_apr_pct": round(cand["entry_fixed_apr_pct"], 4),
                "last_floating_apr_pct": round(cand["floating_apr_pct"], 4),
                "ewma_floating_apr_pct": round(cand.get("ewma_floating_apr_pct", cand["floating_apr_pct"]), 4),
                "cum_neg_bleed_bps": 0.0,
                "last_mark_apr_pct": round(cand["mark_apr_pct"], 4),
                "days_to_maturity": round(cand["days_to_maturity"], 3),
                "entry_days_to_maturity": round(cand["days_to_maturity"], 3),
                "hours_to_maturity": cand["hours_to_maturity"],
                "min_payback_hours_at_entry": cand["min_payback_hours_at_entry"],
                "gross_locked_roe_apr_pct": cand["gross_locked_roe_apr_pct"],
                "breakeven_days": cand["breakeven_days"],
                "spread_abs_apr_pct": cand["spread_abs_apr_pct"],
                "spread_apr_pct": cand["edge_apr_pct"],
                "entry_spread_apr_pct": cand["edge_apr_pct"],
                "live_spread_apr_pct": cand["edge_apr_pct"],
                "hurdle_apr_pct": cand["hurdle_apr_pct"],
                "entry_edge_apr_pct": cand["edge_apr_pct"],
                "maturity_ts": as_int(cand.get("maturity_ts"), 0),
                "low_edge_streak": 0,
                "edge_inverted_since_ms": None,
                "edge_inverted_hours": 0.0,
                "mtm_value_usd": round(init_mtm, 4),
                "opened_ms": ts_ms,
                "hours_held": 0.0,
                "cum_funding_usd": 0.0,
                "cum_settle_fee_usd": 0.0,
                "cum_cost_usd": round(entry_cost, 4),
                "net_pnl_usd": round(init_mtm - entry_cost, 4),
                "missing_ticks": 0,
                "is_spread_market": bool(cand.get("is_spread_market", False)),
                "floating_reference_source": str(cand.get("floating_reference_source") or "boros_api"),
                "signal_source": (
                    "ewma_14d_floating"
                    if (cfg.use_term_ewma_exit_reference and cfg.prefer_ewma_14d)
                    else ("ewma_72h_floating" if cfg.use_term_ewma_exit_reference else "spot_1h_funding")
                ),
                "spot_apr_at_entry": round(cand["floating_apr_pct"], 2),
                "ewma_24h_apr_at_entry": round(cand.get("ewma_floating_apr_pct", cand["floating_apr_pct"]), 2),
                "ewma_7d_apr_at_entry": round(
                    as_float(cand.get("ewma_7d_floating_apr_pct"), cand.get("ewma_floating_apr_pct", cand["floating_apr_pct"])),
                    2,
                ),
                "capital_lock_multiplier": round(cand_mr, 4),
                "locked_roe_at_entry_pct": round(cand["gross_locked_roe_apr_pct"], 2),
                "benchmark_tier0_apr_at_entry": round(float(tier0_hurdle_apr_pct), 2),
                "hours_to_maturity_at_entry": round(cand["hours_to_maturity"], 2),
            }
            opened_count += 1
            if cand_venue == "hyperliquid":
                open_hl_slots += 1
            elif cand_venue in _BOROS_SOLO_CEX_VENUES:
                open_cex_slots += 1
            if cand_vk is not None:
                open_vum_keys.add(cand_vk)
            if sym_u:
                open_symbols.add(sym_u)
            trade_rows.append(
                {
                    "ts_ms": ts_ms,
                    "opened_ms": ts_ms,
                    "trade_id": open_trade_id,
                    "action": "OPEN",
                    "market_id": mid,
                    "venue": cand_venue,
                    "symbol": cand["symbol"],
                    "side": cand["side"],
                    "notional_usd": eff_slot_notional,
                    "entry_fixed_apr_pct": cand["entry_fixed_apr_pct"],
                    "entry_edge_apr_pct": cand["edge_apr_pct"],
                    "entry_spread_apr_pct": cand["edge_apr_pct"],
                    "exit_mark_apr_pct": cand["mark_apr_pct"],
                    "days_to_maturity": cand["days_to_maturity"],
                    "hours_to_maturity_at_entry": round(cand["hours_to_maturity"], 2),
                    "min_payback_hours_at_entry": cand["min_payback_hours_at_entry"],
                    "gross_locked_roe_apr_pct": cand["gross_locked_roe_apr_pct"],
                    "locked_roe_at_entry_pct": round(cand["gross_locked_roe_apr_pct"], 2),
                    "capital_lock_multiplier": round(cand_mr, 4),
                    "benchmark_tier0_apr_at_entry": round(float(tier0_hurdle_apr_pct), 2),
                    "signal_source": (
                        "ewma_14d_floating"
                        if (cfg.use_term_ewma_exit_reference and cfg.prefer_ewma_14d)
                        else ("ewma_72h_floating" if cfg.use_term_ewma_exit_reference else "spot_1h_funding")
                    ),
                    "spot_apr_at_entry": round(cand["floating_apr_pct"], 2),
                    "ewma_24h_apr_at_entry": round(cand.get("ewma_floating_apr_pct", cand["floating_apr_pct"]), 2),
                    "ewma_7d_apr_at_entry": round(
                        as_float(cand.get("ewma_7d_floating_apr_pct"), cand.get("ewma_floating_apr_pct", cand["floating_apr_pct"])),
                        2,
                    ),
                    "funding_pnl_usd": 0.0,
                    "basis_pnl_usd": round(init_mtm, 4),
                    "settle_fee_usd": 0.0,
                    "cost_usd": round(entry_cost, 4),
                    "hours_held": 0.0,
                    "final_net_pnl_usd": round(init_mtm - entry_cost, 4),
                    "reason": f"edge({cand['edge_apr_pct']:+.2f}%>={cand['hurdle_apr_pct']:.2f}%)",
                }
            )

    # 4. Finalize equity, drawdown, collateral, Tier-0 idle cash sweep & persist atomically
    tick_net_pnl = tick_funding_usd + tick_mtm_usd + tick_reserve_yield_usd - tick_costs_usd
    state["equity_usd"] = round(as_float(state.get("equity_usd"), cfg.starting_capital_usd) + tick_net_pnl, 4)
    state["cum_funding_usd"] = round(as_float(state.get("cum_funding_usd")) + tick_funding_usd, 4)
    state["cum_mtm_usd"] = round(as_float(state.get("cum_mtm_usd")) + tick_mtm_usd, 4)
    state["cum_costs_usd"] = round(as_float(state.get("cum_costs_usd")) + tick_costs_usd, 4)
    state["last_tick_ms"] = prev_ms if nav_guard_triggered else ts_ms
    state["last_clamped_ms"] = ts_ms if nav_guard_triggered else 0
    state["nav_guard_triggered"] = nav_guard_triggered
    state["nav_guard_reason"] = nav_guard_reason
    state["nav_guard_pending_ms"] = nav_guard_pending
    state["nav_guard_pending_ret_pct"] = nav_guard_pending_ret
    state["positions"] = positions
    state["floating_ewma_by_market"] = ewma_map
    state["snapshot_observed_at_ms"] = snap_obs_ms
    _update_collateral_and_dd(state)
    apply_idle_cash_reserve_sweep_to_state(
        state,
        now_ms=ts_ms,
        locked_capital_usd=as_float(state.get("collateral_used_usd"), 0.0),
        equity_usd=as_float(state.get("equity_usd"), cfg.starting_capital_usd),
        reserve_apr_pct=float(idle_accrual["reserve_apr_pct"]),
        tick_reserve_yield_usd=tick_reserve_yield_usd,
        has_open_positions=bool(positions),
        margin_buffer_share=cfg.margin_buffer_share,
        prev_swept_usd=float(idle_accrual["prev_swept_usd"]),
        prev_last_idle_ms=int(idle_accrual["last_idle_accrual_ms"]),
        signal_triggered=(opened_count > 0),
        nav_guard_triggered=nav_guard_triggered,
        enabled=cfg.enable_idle_cash_sweep,
    )
    summary = build_summary(state)
    state["summary"] = summary

    tick_row = {
        "ts_ms": ts_ms,
        "dt_hours": round(dt_hours, 3),
        "equity_usd": state["equity_usd"],
        "open_positions": len(positions),
        "gross_notional_usd": state["gross_notional_usd"],
        "collateral_used_usd": state["collateral_used_usd"],
        "idle_cash_usd": state["idle_cash_usd"],
        "swept_treasury_usd": state["swept_treasury_usd"],
        "tick_funding_usd": round(tick_funding_usd, 4),
        "tick_mtm_usd": round(tick_mtm_usd, 4),
        "tick_reserve_yield_usd": round(tick_reserve_yield_usd, 4),
        "tick_idle_yield_usd": round(tick_reserve_yield_usd, 4),
        "tick_costs_usd": round(tick_costs_usd, 4),
        "tick_net_pnl_usd": round(tick_net_pnl, 4),
        "opened_count": opened_count,
        "closed_count": sum(1 for t in trade_rows if t["action"] == "CLOSE"),
        "nav_guard_triggered": nav_guard_triggered,
    }
    from hl_quant.hl_telemetry_diagnostics import stamp_strategy_tick_artifacts

    stamp_strategy_tick_artifacts(state, trade_rows, cfg=admission.config if admission else cfg, ts_ms=ts_ms, tick_rows=[tick_row])
    commit_paper_tick(state_dir, state, ticks=[tick_row], trades=trade_rows, json_default=None)

    return {
        "status": "ok",
        "tick": tick_row,
        "state": state,
        "summary": summary,
        "trades": trade_rows,
        "markets_scanned": len(markets),
    }


def format_boros_paper_markdown(result: dict[str, Any]) -> str:
    st = result["state"]
    tk = result["tick"]
    sm = result.get("summary") or build_summary(st)
    ts = datetime.fromtimestamp(tk["ts_ms"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"# Pendle Boros YU Paper Sleeve ({ts})",
        "",
        f"- **Equity:** `${sm['equity_usd']:,.2f}` (`{sm['return_pct']:+.3f}%` · Share `${sm['share_price']:.4f}` · MaxDD `{sm['max_dd_pct']:.2f}%`)",
        f"- **Open Positions:** `{sm['open_positions']}` · Leverage `{sm['leverage']:.2f}x` · Collateral Used `${st.get('collateral_used_usd', 0.0):,.2f}`",
        f"- **Cumulative PnL:** Funding `{sm['funding_pnl_usd']:+.2f}$` + MTM `{st.get('cum_mtm_usd', 0.0):+.2f}$` - Costs `{sm['costs_usd']:.2f}$`",
    ]
    if st.get("positions"):
        lines.extend(["", "| Market | Side | TTM | Fixed Entry | Float | MTM | Net PnL |", "|---|---|---:|---:|---:|---:|---:|"])
        for p in st["positions"].values():
            lines.append(
                f"| `{p.get('symbol') or p.get('market_id')}` | {p['side']} | {p['days_to_maturity']:.1f}d | "
                f"{p['entry_fixed_apr_pct']:+.2f}% | {p['last_floating_apr_pct']:+.2f}% | "
                f"{p['mtm_value_usd']:+.2f}$ | **{p['net_pnl_usd']:+.2f}$** |"
            )
    return "\n".join(lines) + "\n"


def format_boros_paper_telegram_rich_html(result: dict[str, Any]) -> str:
    st = result["state"]
    tk = result["tick"]
    sm = result.get("summary") or build_summary(st)
    ts = datetime.fromtimestamp(tk["ts_ms"] / 1000, tz=timezone.utc).strftime("%d.%m %H:%M UTC")
    dot = "🟢" if sm["return_pct"] >= 0 else "🔴"
    return (
        f"<h1>🔒 Pendle Boros Paper Sleeve · {html.escape(ts)}</h1>"
        f"<p>{dot} <b>Equity:</b> ${sm['equity_usd']:,.2f} ({sm['return_pct']:+.3f}%)<br>"
        f"<b>Positions:</b> {sm['open_positions']} · Funding {sm['funding_pnl_usd']:+.2f}$ · Costs -{sm['costs_usd']:.2f}$</p>"
    )
