"""Read-only Hyperliquid Micro-Alpha Paper Sleeve (:00 Settlement + H2 Liq-Wall Bounce).

Zero orders placed. Consumes ``hl_liq_funding/latest.json`` or
``hl_liq_funding_alpha/snapshot.json`` (or an in-memory
``LiquidationAndFundingAlphaSnapshot`` / dict) and simulates two orthogonal micro-sleeves:

1. **``:00`` Hourly Funding Settlement Sleeve**:
   Filters strictly to liquid coins (``open_interest_usd >= $10M``) with positive
   5-minute settlement capture (``net_capture_5m_bps >= 5.0``) and simulates passive
   ALO round-trip capture with maker fees.
2. **``H2`` Liquidation-Wall Bounce Sleeve**:
   Detects asymmetric liquidation clusters (``>= $25M`` wall within ``3%`` of mark)
   and simulates deep passive ALO bounce orders placed ``-1.5%..-3.5%`` beyond the
   wall with tight take-profit / stop-loss.

Includes atomic ``state.json`` / ``ticks.parquet`` / ``trades.parquet`` persistence,
idempotent hourly clock, bounded NAV sanity guard, and standardized ``summary`` dict.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import html
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import pandas as pd

from hl_quant.hl_autopilot import (
    apply_treasury_auto_sweep_to_state,
    compute_treasury_auto_sweep,
)
from hl_quant.hl_liquidation_and_funding_alpha import (
    CoinLiquidationCluster,
    HourlyFundingMicroRow,
    LiquidationAndFundingAlphaSnapshot,
)
from hl_quant.hl_payback import resolve_live_reserve_benchmark_apr
from hl_quant.hl_telemetry_diagnostics import finalize_closed_position_timeline, record_gate_rejection
from hl_quant.common.io import write_json_atomic
from hl_quant.common.num import as_float, opt_finite_float

# Legacy private aliases kept for backward-compatible external access
# (canonical implementations live in ``hl_quant.common``).
_f = as_float
_opt_f = opt_finite_float

NAV_GUARD_CONFIRM_MS = 3_600_000
HOURS_PER_YEAR = 8_760.0


@dataclass(frozen=True, slots=True)
class MicroAlphaPaperConfig:
    starting_capital_usd: float = 25_000.0
    max_slots: int = 6
    settlement_slot_notional_usd: float = 4_000.0
    bounce_slot_notional_usd: float = 3_500.0
    settlement_min_oi_usd: float = 10_000_000.0
    settlement_min_capture_5m_bps: float = 5.0
    settlement_liquid_1m_coins: tuple[str, ...] = ("BTC", "ETH", "SOL", "kPEPE", "HYPE")
    settlement_entry_lead_sec: int = 45
    settlement_max_hold_minutes: float = 0.0
    min_tick_interval_ms: int = 0
    maker_fee_bps: float = 1.5
    taker_fee_bps: float = 4.5
    h2_min_wall_usd: float = 25_000_000.0
    h2_max_wall_dist_pct: float = 3.0
    h2_min_asymmetry_ratio: float = 1.5
    h2_bounce_offset_min_pct: float = 1.5
    h2_bounce_offset_max_pct: float = 3.5
    h2_default_offset_pct: float = 2.0
    h2_take_profit_bps: float = 45.0
    h2_stop_loss_bps: float = 35.0
    h2_max_hold_hours: float = 12.0
    max_tick_nav_jump_pct: float = 8.0
    settlement_min_capture_1m_bps: float = 0.0
    settlement_post_hour_max_minutes: float = 0.0
    settlement_min_post_hour_close_minutes: float = 0.0
    enforce_settlement_entry_window: bool = False
    settlement_entry_window_start_sec: int = 54 * 60
    settlement_entry_window_end_sec: int = 59 * 60 + 45
    allow_long_negative_funding: bool = False
    settlement_min_abs_apr_pct: float = 0.0
    settlement_min_pos_apr_pct: float = 0.0  # > 0 sets an asymmetric lower floor for positive funding (short-perp) entries
    settlement_short_positive_funding_only: bool = False  # True blocks negative-expectancy LONG-negative-funding :00 trades
    h2_bounce_enabled: bool = True  # False disables placing new H2 bounce resting orders while still managing legacy orders
    settlement_use_maker_alo: bool = True
    settlement_beta_hedge: bool = False
    settlement_hedge_coin: str = "BTC"
    settlement_default_beta: float = 1.0
    settlement_blocked_coins: tuple[str, ...] = ()
    settlement_margin_ratio: float = 0.25
    bounce_margin_ratio: float | None = None
    min_free_cash_share: float = 0.05
    settlement_enable_residual_vol_sizing: bool = False
    settlement_target_residual_vol_18m_bps: float = 35.0
    settlement_min_vol_scale: float = 0.25
    settlement_max_vol_scale: float = 1.0
    settlement_min_snr: float = 0.0  # > 0 requires selected_cap_bps / residual_vol_18m_bps >= threshold
    settlement_fail_closed_missing_residual_vol: bool = False
    max_funding_age_minutes: float = 75.0
    max_snapshot_age_hours: float = 6.0
    idle_cash_lending_apr_pct: float = 0.0
    reserve_sweep_enabled: bool | None = None
    use_live_reserve_benchmark: bool = True
    margin_buffer_share: float = 0.10
    settlement_tier2_min_oi_usd: float = 0.0  # > 0 enables Tier-2 mid-cap OI band (e.g. $5M..$10M) at reduced size & stricter SNR
    settlement_tier2_slot_scale: float = 0.45
    settlement_tier2_min_snr: float = 0.18
    settlement_tier2_max_spread_bps: float = 10.0
    # Universal economic EV spread gate across BOTH Tier-1 & Tier-2 (enabled in prod CLI/scheduler)
    enable_economic_spread_gate: bool = False
    settlement_max_spread_bps: float = 25.0
    settlement_spread_ev_mult: float = 2.0
    settlement_wide_spread_scale_bps: float = 10.0
    settlement_wide_spread_slot_scale: float = 0.50
    fail_closed_missing_bbo_spread: bool = True
    settlement_maker_l1_queue_slip_fraction: float = 0.50  # Passive ALO queue/adverse-selection slip share of verified L1 BBO spread
    settlement_maker_impact_fallback_scale: float = 0.25  # Scale $50k-$100k impactPxs fallback down for <=$6k ALO clips when L1 BBO unavailable
    # Lever 8: Maker ALO 1.5-2.0 bps RT cost model, net-positive funding hurdle, dynamic SL, ex-outlier Sharpe
    settlement_alo_rt_cost_bps: float = 0.0  # > 0 overrides 2*maker_fee_bps for :00 settlement ALO (e.g. 1.75 bps RT)
    settlement_min_net_funding_bps: float = 0.0  # > 0 requires |funding_hourly_bps| >= total_rt_cost_bps + hurdle
    settlement_stop_loss_bps: float = 0.0
    settlement_stop_loss_rvol_mult: float = 2.0
    losing_coin_cooldown_hours: float = 4.0  # Per-coin cooldown (hours) after a losing :00 settlement close
    # Wave-13 opt-in clip-scaled OI gate: lower floor to $1.5M, cap notional <= 0.25% OI, enforce <= 5 bps BBO/L2 slip
    enable_oi_scaled_clip_gate: bool = False
    settlement_oi_scaled_min_oi_usd: float = 1_500_000.0
    settlement_max_clip_oi_share: float = 0.0025
    settlement_oi_scaled_max_slippage_bps: float = 5.0
    # Hypothesis #4: Opt-in adaptive L2 clip sizing when full clip exceeds L2 slippage cap
    enable_adaptive_l2_clip: bool | None = None
    min_adaptive_clip_scale: float = 0.25
    min_adaptive_clip_usd: float = 100.0

    @property
    def effective_settlement_rt_cost_bps(self) -> float:
        """Return effective round-trip maker cost (bps) for :00 settlement measurement and accounting."""
        if self.settlement_alo_rt_cost_bps > 0.0:
            return float(self.settlement_alo_rt_cost_bps)
        return 2.0 * float(self.maker_fee_bps)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _adaptive_l2_clip_env_enabled() -> bool:
    return os.environ.get("HL_MICRO_ALPHA_ADAPTIVE_L2_CLIP", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _extract_l2_levels(
    raw_book: Any,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]] | None:
    """Normalize raw L2 book ``(bids, asks)``, ``{"bids": ..., "asks": ...}``, or HL ``{"levels": [bids, asks]}``."""
    if raw_book is None:
        return None
    bids_raw: Any = None
    asks_raw: Any = None
    if isinstance(raw_book, dict):
        if "levels" in raw_book and isinstance(raw_book["levels"], (list, tuple)) and len(raw_book["levels"]) >= 2:
            bids_raw, asks_raw = raw_book["levels"][0], raw_book["levels"][1]
        else:
            bids_raw, asks_raw = raw_book.get("bids"), raw_book.get("asks")
    elif isinstance(raw_book, (list, tuple)) and len(raw_book) == 2:
        bids_raw, asks_raw = raw_book[0], raw_book[1]
    if not isinstance(bids_raw, (list, tuple)) or not isinstance(asks_raw, (list, tuple)):
        return None
    bids: list[tuple[float, float]] = []
    asks: list[tuple[float, float]] = []
    for row in bids_raw:
        try:
            px = float(row["px"] if isinstance(row, dict) else row[0])
            sz = float(row["sz"] if isinstance(row, dict) else row[1])
        except (TypeError, ValueError, KeyError, IndexError):
            continue
        if math.isfinite(px) and math.isfinite(sz) and px > 0.0 and sz > 0.0:
            bids.append((px, sz))
    for row in asks_raw:
        try:
            px = float(row["px"] if isinstance(row, dict) else row[0])
            sz = float(row["sz"] if isinstance(row, dict) else row[1])
        except (TypeError, ValueError, KeyError, IndexError):
            continue
        if math.isfinite(px) and math.isfinite(sz) and px > 0.0 and sz > 0.0:
            asks.append((px, sz))
    if not bids or not asks:
        return None
    bids.sort(key=lambda t: -t[0])
    asks.sort(key=lambda t: t[0])
    if bids[0][0] > asks[0][0]:
        return None
    return bids, asks


def _compute_l2_book_slip_bps(
    levels: tuple[list[tuple[float, float]], list[tuple[float, float]]],
    *,
    side: str,
    clip_usd: float,
) -> float | None:
    """Compute exact one-way L2 VWAP slippage (bps vs mid) for ``clip_usd``; returns ``None`` if depth insufficient."""
    if clip_usd <= 0.0:
        return None
    bids, asks = levels
    bb, ba = bids[0][0], asks[0][0]
    mid = 0.5 * (bb + ba)
    if mid <= 0.0 or bb > ba:
        return None
    is_sell = str(side).strip().lower() == "short"
    book_side = bids if is_sell else asks
    rem_usd = float(clip_usd)
    filled_usd = 0.0
    filled_qty = 0.0
    for px, sz in book_side:
        lvl_usd = px * sz
        take_usd = min(rem_usd, lvl_usd)
        if take_usd > 0.0:
            filled_usd += take_usd
            filled_qty += take_usd / px
            rem_usd -= take_usd
        if rem_usd <= 1e-6:
            break
    if filled_usd < float(clip_usd) * 0.98 or filled_qty <= 0.0:
        return None
    vwap = filled_usd / filled_qty
    slip = ((mid - vwap) / mid * 1e4) if is_sell else ((vwap - mid) / mid * 1e4)
    return round(max(0.0, float(slip)), 4)


def _find_adaptive_l2_clip(
    *,
    full_clip_usd: float,
    max_slip_bps: float,
    min_scale: float,
    min_clip_usd: float,
    l2_levels: tuple[list[tuple[float, float]], list[tuple[float, float]]] | None,
    side: str,
    full_scalar_slip_bps: float | None,
    tob_floor_bps: float = 0.0,
    concave_eta: float = 0.55,
) -> tuple[float | None, float | None, float]:
    """Monotonically search downward in ``[min_clip, full_clip]`` for the largest clip with ``slip <= max_slip_bps``."""
    full_clip = float(full_clip_usd)
    if full_clip <= 0.0 or max_slip_bps <= 0.0:
        return None, None, 0.0
    eff_min_scale = max(0.05, min(1.0, float(min_scale)))
    eff_min_clip = max(float(min_clip_usd), round(full_clip * eff_min_scale, 2))
    if eff_min_clip > full_clip + 1e-6:
        return None, None, 0.0

    def _eval_slip(clip_val: float) -> float | None:
        if l2_levels is not None:
            return _compute_l2_book_slip_bps(l2_levels, side=side, clip_usd=clip_val)
        if full_scalar_slip_bps is None or not math.isfinite(full_scalar_slip_bps):
            return None
        ratio = max(0.0, min(1.0, clip_val / full_clip))
        base = max(0.0, min(float(tob_floor_bps), float(full_scalar_slip_bps)))
        impact_part = max(0.0, float(full_scalar_slip_bps) - base)
        return round(base + impact_part * (ratio ** concave_eta), 4)

    min_slip = _eval_slip(eff_min_clip)
    if min_slip is None or (not math.isfinite(min_slip)) or min_slip > max_slip_bps + 1e-9:
        return None, min_slip, 0.0

    lo = eff_min_clip
    hi = full_clip
    best_clip = eff_min_clip
    for _ in range(14):
        mid = round(0.5 * (lo + hi), 2)
        if mid <= lo + 0.5:
            break
        m_slip = _eval_slip(mid)
        if m_slip is not None and math.isfinite(m_slip) and m_slip <= max_slip_bps + 1e-9:
            best_clip = mid
            lo = mid
        else:
            hi = mid

    best_clip = round(min(full_clip, max(eff_min_clip, best_clip)), 2)
    final_slip = _eval_slip(best_clip)
    if final_slip is None or final_slip > max_slip_bps + 1e-9:
        best_clip = round(eff_min_clip, 2)
        final_slip = min_slip
    scale = round(best_clip / full_clip, 4)
    return best_clip, final_slip, scale


def _int_safe(v: object, default: int = 0) -> int:
    if v is None or isinstance(v, bool) or type(v).__name__ in ("bool", "bool_"):
        return default
    if isinstance(v, int):
        return v
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    if not math.isfinite(x):
        return default
    try:
        return int(x)
    except (TypeError, ValueError, OverflowError):
        return default


def _append_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    new_df = pd.DataFrame(rows)
    if path.is_file():
        old = pd.read_parquet(path)
        combined = pd.concat([old, new_df], ignore_index=True)
    else:
        combined = new_df
    tmp = path.with_suffix(".tmp.parquet")
    combined.to_parquet(tmp, index=False)
    tmp.replace(path)


def _sanitize_bounce_position(raw_pos: dict[str, Any], cfg: MicroAlphaPaperConfig) -> dict[str, Any]:
    pos = dict(raw_pos)
    pos["coin"] = str(pos.get("coin") or "").strip().upper()
    pos["sleeve"] = str(pos.get("sleeve") or "h2_bounce")
    pos["status"] = str(pos.get("status") or "resting_alo")
    pos["side"] = str(pos.get("side") or "long")
    pos["notional_usd"] = max(0.0, as_float(pos.get("notional_usd"), cfg.bounce_slot_notional_usd))
    pos["wall_usd"] = max(0.0, as_float(pos.get("wall_usd"), 0.0))
    pos["wall_dist_pct"] = max(0.0, as_float(pos.get("wall_dist_pct"), 0.0))
    pos["bounce_offset_pct"] = max(0.0, as_float(pos.get("bounce_offset_pct"), 0.0))
    pos["limit_px"] = max(0.0, as_float(pos.get("limit_px"), 0.0))
    pos["tp_px"] = max(0.0, as_float(pos.get("tp_px"), 0.0))
    pos["sl_px"] = max(0.0, as_float(pos.get("sl_px"), 0.0))
    pos["opened_ms"] = max(0, _int_safe(pos.get("opened_ms"), 0))
    pos["hours_held"] = max(0.0, as_float(pos.get("hours_held"), 0.0))
    pos["cum_pnl_usd"] = as_float(pos.get("cum_pnl_usd"), 0.0)
    pos["cum_cost_usd"] = as_float(pos.get("cum_cost_usd"), 0.0)
    pos["net_pnl_usd"] = as_float(pos.get("net_pnl_usd"), pos["cum_pnl_usd"] - pos["cum_cost_usd"])
    if "entry_px" in pos:
        pos["entry_px"] = max(0.0, as_float(pos.get("entry_px"), pos["limit_px"]))
    if "last_px" in pos:
        pos["last_px"] = max(0.0, as_float(pos.get("last_px"), pos.get("entry_px", pos["limit_px"])))
    if "qty" in pos:
        pos["qty"] = max(0.0, as_float(pos.get("qty"), 0.0))
    for k, v in list(pos.items()):
        if isinstance(v, float) and not math.isfinite(v):
            pos[k] = 0.0
    return pos


def _sanitize_settlement_position(raw_pos: dict[str, Any], cfg: MicroAlphaPaperConfig) -> dict[str, Any]:
    pos = dict(raw_pos)
    pos["coin"] = str(pos.get("coin") or "").strip().upper()
    pos["side"] = str(pos.get("side") or "short")
    pos["notional_usd"] = max(0.0, as_float(pos.get("notional_usd"), cfg.settlement_slot_notional_usd))
    pos["entry_mark_px"] = max(0.0, as_float(pos.get("entry_mark_px"), 0.0))
    pos["funding_hourly_bps"] = as_float(pos.get("funding_hourly_bps"), 0.0)
    pos["opened_ms"] = max(0, _int_safe(pos.get("opened_ms"), 0))
    pos["opened_snap_ms"] = max(0, _int_safe(pos.get("opened_snap_ms"), 0))
    pos["settlement_hour_ms"] = max(0, _int_safe(pos.get("settlement_hour_ms"), 0))
    pos["exit_horizon_min"] = max(1, _int_safe(pos.get("exit_horizon_min"), 5))
    pos["entry_lead_sec"] = max(0, _int_safe(pos.get("entry_lead_sec"), cfg.settlement_entry_lead_sec))
    pos["beta_hedged"] = bool(pos.get("beta_hedged", False))
    if "hedge_coin" in pos:
        pos["hedge_coin"] = str(pos.get("hedge_coin") or cfg.settlement_hedge_coin).strip().upper()
    for hk in (
        "hedge_entry_px",
        "hedge_notional_usd",
        "beta_value",
        "unhedged_beta_usd",
        "entry_fee_usd",
        "margin_locked_usd",
        "vol_scale",
        "adaptive_clip_scale",
    ):
        if hk in pos:
            pos[hk] = max(0.0, as_float(pos.get(hk), 0.0))
    for opt_k in ("residual_vol_18m_bps", "snr", "entry_l2_slip_bps"):
        if opt_k in pos:
            pos[opt_k] = opt_finite_float(pos.get(opt_k))
    if "adaptive_l2_resized" in pos:
        pos["adaptive_l2_resized"] = bool(pos.get("adaptive_l2_resized", False))
    if "hedge_funding_hourly_bps" in pos:
        pos["hedge_funding_hourly_bps"] = as_float(pos.get("hedge_funding_hourly_bps"), 0.0)
    if "opened_lag_sec" in pos and pos.get("opened_lag_sec") is not None:
        pos["opened_lag_sec"] = as_float(pos.get("opened_lag_sec"), 0.0)
    if "entry_funding_apr_pct" in pos:
        pos["entry_funding_apr_pct"] = as_float(pos.get("entry_funding_apr_pct"), 0.0)
    for k, v in list(pos.items()):
        if isinstance(v, float) and not math.isfinite(v):
            pos[k] = 0.0
    return pos


def _load_or_init_state(state_path: Path, cfg: MicroAlphaPaperConfig) -> dict[str, Any]:
    if state_path.is_file():
        try:
            st = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            st = None
        if isinstance(st, dict):
            start_cap = as_float(st.get("starting_capital_usd"), cfg.starting_capital_usd)
            if start_cap <= 0.0:
                start_cap = cfg.starting_capital_usd
            st["starting_capital_usd"] = start_cap
            st["equity_usd"] = as_float(st.get("equity_usd"), start_cap)
            st["hwm_equity_usd"] = max(start_cap, as_float(st.get("hwm_equity_usd"), st["equity_usd"]), st["equity_usd"])
            st["max_dd_pct"] = max(0.0, as_float(st.get("max_dd_pct"), 0.0))
            st["current_dd_pct"] = max(0.0, as_float(st.get("current_dd_pct"), 0.0))
            raw_cum_funding = as_float(st.get("cum_funding_usd"), 0.0)
            raw_cum_capture = as_float(st.get("cum_settlement_capture_usd"), 0.0)
            if "cum_settlement_price_pnl_usd" not in st and "cum_settlement_capture_usd" in st:
                # Idempotent one-time migration of legacy ledgers where cum_funding_usd stored
                # funding + settlement price/hedge PnL while cum_settlement_capture_usd stored pure funding.
                st["cum_funding_usd"] = round(raw_cum_capture, 4)
                st["cum_settlement_price_pnl_usd"] = round(raw_cum_funding - raw_cum_capture, 4)
            else:
                st["cum_funding_usd"] = raw_cum_funding
                st["cum_settlement_price_pnl_usd"] = as_float(st.get("cum_settlement_price_pnl_usd"), 0.0)
            st["cum_settlement_capture_usd"] = raw_cum_capture
            st["cum_hedge_pnl_usd"] = as_float(st.get("cum_hedge_pnl_usd"), 0.0)
            st["cum_bounce_pnl_usd"] = as_float(st.get("cum_bounce_pnl_usd"), 0.0)
            st["cum_costs_usd"] = as_float(st.get("cum_costs_usd"), 0.0)
            st["cum_idle_yield_usd"] = max(0.0, as_float(st.get("cum_idle_yield_usd"), as_float(st.get("reserve_yield_usd"), 0.0)))
            st["cum_tier0_lending_yield_usd"] = max(
                st["cum_idle_yield_usd"], as_float(st.get("cum_tier0_lending_yield_usd"), st["cum_idle_yield_usd"])
            )
            st["reserve_yield_usd"] = round(st["cum_idle_yield_usd"], 4)
            st["idle_cash_yield_usd"] = round(st["cum_idle_yield_usd"], 4)
            st["reserve_apr_pct"] = max(0.0, as_float(st.get("reserve_apr_pct"), as_float(st.get("treasury_lending_apr_pct"), 0.0)))
            st["reserve_sweep_enabled"] = bool(st.get("reserve_sweep_enabled", False))
            st["swept_treasury_usd"] = max(0.0, as_float(st.get("swept_treasury_usd"), as_float(st.get("pooled_treasury_usd"), 0.0)))
            st["pooled_treasury_usd"] = max(0.0, as_float(st.get("pooled_treasury_usd"), st["swept_treasury_usd"]))
            st["idle_cash_usd"] = max(0.0, as_float(st.get("idle_cash_usd"), st["equity_usd"]))
            st["free_cash_usd"] = max(0.0, as_float(st.get("free_cash_usd"), st["idle_cash_usd"]))
            st["margin_locked_usd"] = max(0.0, as_float(st.get("margin_locked_usd"), 0.0))
            st["avg_unhedged_beta_usd"] = max(0.0, as_float(st.get("avg_unhedged_beta_usd"), 0.0))
            st["unhedged_beta_sum_usd"] = max(0.0, as_float(st.get("unhedged_beta_sum_usd"), 0.0))
            st["unhedged_beta_samples"] = max(0, _int_safe(st.get("unhedged_beta_samples"), 0))
            st["last_tick_ms"] = max(0, _int_safe(st.get("last_tick_ms"), 0))
            st["last_idle_accrual_ms"] = max(0, _int_safe(st.get("last_idle_accrual_ms"), st["last_tick_ms"]))
            st["last_clamped_ms"] = max(0, _int_safe(st.get("last_clamped_ms"), 0))
            st["snapshot_observed_at_ms"] = max(0, _int_safe(st.get("snapshot_observed_at_ms"), 0))
            raw_rets = st.get("closed_trade_returns_bps")
            clean_rets = (
                [float(x) for x in raw_rets if opt_finite_float(x) is not None][-1000:]
                if isinstance(raw_rets, list)
                else []
            )
            st["closed_trade_returns_bps"] = clean_rets
            st["closed_trades_count"] = max(
                0,
                _int_safe(
                    st.get("closed_trades_count"),
                    _int_safe(st.get("settlement_trades_count"), 0) + _int_safe(st.get("bounce_trades_count"), 0),
                ),
            )
            st["sharpe_ex_outliers"] = as_float(
                st.get("sharpe_ex_outliers"),
                compute_sharpe_ex_outliers(clean_rets),
            )
            raw_positions = st.get("positions")
            if isinstance(raw_positions, dict):
                clean_positions: dict[str, dict[str, Any]] = {}
                for k, v in raw_positions.items():
                    if isinstance(v, dict):
                        sp = _sanitize_bounce_position(v, cfg)
                        if not sp["coin"]:
                            sp["coin"] = str(k).strip().upper()
                        clean_positions[str(k)] = sp
                st["positions"] = clean_positions
            else:
                st["positions"] = {}
            raw_settlement = st.get("settlement_positions")
            if isinstance(raw_settlement, dict):
                clean_settlement: dict[str, dict[str, Any]] = {}
                for k, v in raw_settlement.items():
                    if isinstance(v, dict):
                        ssp = _sanitize_settlement_position(v, cfg)
                        if not ssp["coin"]:
                            ssp["coin"] = str(k).strip().upper()
                        clean_settlement[str(k)] = ssp
                st["settlement_positions"] = clean_settlement
            else:
                st["settlement_positions"] = {}
            raw_seen = st.get("seen_settlement_keys")
            st["seen_settlement_keys"] = [str(k) for k in raw_seen if isinstance(k, str)] if isinstance(raw_seen, list) else []
            raw_coin_cd = st.get("coin_loss_cooldown_until_ms")
            st["coin_loss_cooldown_until_ms"] = (
                {
                    str(k).strip().upper(): _int_safe(v, 0)
                    for k, v in raw_coin_cd.items()
                    if str(k).strip() and _int_safe(v, 0) > 0
                }
                if isinstance(raw_coin_cd, dict)
                else {}
            )
            st["settlement_trades_count"] = max(0, _int_safe(st.get("settlement_trades_count"), 0))
            st["bounce_trades_count"] = max(0, _int_safe(st.get("bounce_trades_count"), 0))
            st["signals_passed_count"] = max(0, _int_safe(st.get("signals_passed_count"), 0))
            if not isinstance(st.get("gate_rejections"), dict):
                st["gate_rejections"] = {}
            else:
                st["gate_rejections"] = {
                    str(gk): max(0, _int_safe(gv, 0)) for gk, gv in st["gate_rejections"].items()
                }
            if not isinstance(st.get("recent_gate_rejections"), list):
                st["recent_gate_rejections"] = []
            st["nav_guard_triggers"] = max(0, _int_safe(st.get("nav_guard_triggers"), 0))
            st["nav_guard_triggered"] = bool(st.get("nav_guard_triggered", False))
            st["nav_guard_reason"] = str(st.get("nav_guard_reason") or "")
            ng_pend = _int_safe(st.get("nav_guard_pending_ms"), 0)
            st["nav_guard_pending_ms"] = ng_pend if ng_pend > 0 else None
            st["nav_guard_pending_ret_pct"] = opt_finite_float(st.get("nav_guard_pending_ret_pct"))
            for opt_num_k in ("gross_notional_usd", "gross_leverage"):
                if opt_num_k in st:
                    st[opt_num_k] = max(0.0, as_float(st.get(opt_num_k), 0.0))
            if isinstance(st.get("summary"), dict):
                st["summary"] = build_summary(st)
            for k, v in list(st.items()):
                if isinstance(v, float) and not math.isfinite(v):
                    st[k] = 0.0
            return st
    return {
        "starting_capital_usd": cfg.starting_capital_usd,
        "equity_usd": cfg.starting_capital_usd,
        "hwm_equity_usd": cfg.starting_capital_usd,
        "max_dd_pct": 0.0,
        "current_dd_pct": 0.0,
        "cum_funding_usd": 0.0,
        "cum_settlement_price_pnl_usd": 0.0,
        "cum_settlement_capture_usd": 0.0,
        "cum_hedge_pnl_usd": 0.0,
        "cum_bounce_pnl_usd": 0.0,
        "cum_costs_usd": 0.0,
        "cum_idle_yield_usd": 0.0,
        "cum_tier0_lending_yield_usd": 0.0,
        "reserve_yield_usd": 0.0,
        "idle_cash_yield_usd": 0.0,
        "reserve_apr_pct": 0.0,
        "reserve_sweep_enabled": False,
        "swept_treasury_usd": 0.0,
        "pooled_treasury_usd": 0.0,
        "idle_cash_usd": cfg.starting_capital_usd,
        "free_cash_usd": cfg.starting_capital_usd,
        "margin_locked_usd": 0.0,
        "avg_unhedged_beta_usd": 0.0,
        "unhedged_beta_sum_usd": 0.0,
        "unhedged_beta_samples": 0,
        "last_tick_ms": 0,
        "last_idle_accrual_ms": 0,
        "last_clamped_ms": 0,
        "snapshot_observed_at_ms": 0,
        "positions": {},
        "settlement_positions": {},
        "seen_settlement_keys": [],
        "coin_loss_cooldown_until_ms": {},
        "settlement_trades_count": 0,
        "bounce_trades_count": 0,
        "signals_passed_count": 0,
        "gate_rejections": {},
        "recent_gate_rejections": [],
        "nav_guard_triggers": 0,
        "nav_guard_triggered": False,
        "nav_guard_reason": "",
        "nav_guard_pending_ms": None,
        "nav_guard_pending_ret_pct": None,
    }


def _to_dict(item: CoinLiquidationCluster | HourlyFundingMicroRow | dict[str, Any]) -> dict[str, Any]:
    if isinstance(item, (CoinLiquidationCluster, HourlyFundingMicroRow)):
        return asdict(item)
    return dict(item)


def default_snapshot_candidates(state_dir: Path) -> tuple[Path, ...]:
    """Return ordered default snapshot paths shared by scanner discovery and paper tick loading."""
    return (
        state_dir.parent / "hl_liq_funding" / "latest.json",
        state_dir.parent / "hl_liq_funding_alpha" / "snapshot.json",
        state_dir.parent / "hl_liq_funding" / "snapshot.json",
    )


def _load_snapshot(
    snapshot: LiquidationAndFundingAlphaSnapshot | dict[str, Any] | None,
    snapshot_path: Path | None,
    state_dir: Path,
) -> tuple[int, list[dict[str, Any]], list[dict[str, Any]]]:
    if snapshot is not None:
        if isinstance(snapshot, LiquidationAndFundingAlphaSnapshot):
            return (
                max(0, _int_safe(snapshot.observed_at_ms, 0)),
                [_to_dict(c) for c in snapshot.clusters],
                [_to_dict(f) for f in snapshot.funding_micro],
            )
        obs = max(0, _int_safe(snapshot.get("observed_at_ms"), 0))
        clusters = [_to_dict(c) for c in (snapshot.get("clusters") or []) if isinstance(c, (dict, CoinLiquidationCluster))]
        micro = [_to_dict(f) for f in (snapshot.get("funding_micro") or []) if isinstance(f, (dict, HourlyFundingMicroRow))]
        return obs, clusters, micro

    candidates = [snapshot_path] if snapshot_path is not None else list(default_snapshot_candidates(state_dir))
    for p in candidates:
        if p is not None and p.is_file():
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(doc, dict):
                    obs = max(0, _int_safe(doc.get("observed_at_ms"), 0))
                    clusters = [_to_dict(c) for c in (doc.get("clusters") or []) if isinstance(c, dict)]
                    micro = [_to_dict(f) for f in (doc.get("funding_micro") or []) if isinstance(f, dict)]
                    return obs, clusters, micro
            except Exception:
                continue
    return 0, [], []


def _load_onchain_h2_clusters(
    state_dir: Path,
    onchain_snapshot_path: Path | None = None,
    *,
    now_ms: int = 0,
    max_age_hours: float = 2.0,
) -> tuple[int, list[dict[str, Any]]]:
    """Load fresh 15m H2 whale liquidation walls from ``hl_onchain_events/latest_snapshot.json``."""
    path = (
        onchain_snapshot_path
        if onchain_snapshot_path is not None
        else (state_dir.parent / "hl_onchain_events" / "latest_snapshot.json")
    )
    if not path.is_file():
        return 0, []
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return 0, []
    if not isinstance(doc, dict):
        return 0, []
    obs_ms = max(0, _int_safe(doc.get("observed_at_ms") or doc.get("ts_ms"), 0))
    if now_ms > 0 and obs_ms > 0 and max_age_hours > 0.0:
        age_h = (now_ms - obs_ms) / 3_600_000.0
        if age_h > max_age_hours or age_h < -0.5:
            return 0, []
    raw_events = doc.get("h2_events")
    if not isinstance(raw_events, list) or not raw_events:
        return obs_ms, []
    out: list[dict[str, Any]] = []
    for ev in raw_events:
        if not isinstance(ev, dict):
            continue
        coin = str(ev.get("coin") or "").strip().upper()
        mark_px = as_float(ev.get("mark_px"), 0.0)
        if not coin or mark_px <= 0.0:
            continue
        long_0_5 = max(0.0, as_float(ev.get("long_0_5_usd"), 0.0))
        short_0_5 = max(0.0, as_float(ev.get("short_0_5_usd"), 0.0))
        if long_0_5 <= 0.0 and short_0_5 <= 0.0:
            continue
        long_0_2_opt = opt_finite_float(ev.get("long_liq_0_2_usd"))
        long_2_5_opt = opt_finite_float(ev.get("long_liq_2_5_usd"))
        short_0_2_opt = opt_finite_float(ev.get("short_liq_0_2_usd"))
        short_2_5_opt = opt_finite_float(ev.get("short_liq_2_5_usd"))
        has_side_dist = ("nearest_long_dist_pct" in ev) or ("nearest_short_dist_pct" in ev)
        near_l = opt_finite_float(ev.get("nearest_long_dist_pct"))
        near_s = opt_finite_float(ev.get("nearest_short_dist_pct"))
        if not has_side_dist:
            # Legacy snapshot without side-specific distances: only map nearest_wall_pct when a single side has walls;
            # never guess the side from notional when both long and short walls are present.
            wall_pct = opt_finite_float(ev.get("nearest_wall_pct"))
            if long_0_5 > 0.0 and short_0_5 <= 0.0:
                near_l = wall_pct
            elif short_0_5 > 0.0 and long_0_5 <= 0.0:
                near_s = wall_pct
        row_ts = max(obs_ms, _int_safe(ev.get("ts_ms"), 0))
        out.append(
            {
                "coin": coin,
                "mark_px": mark_px,
                "long_liq_0_2_usd": max(0.0, long_0_2_opt) if long_0_2_opt is not None else long_0_5,
                "long_liq_2_5_usd": max(0.0, long_2_5_opt) if long_2_5_opt is not None else 0.0,
                "short_liq_0_2_usd": max(0.0, short_0_2_opt) if short_0_2_opt is not None else short_0_5,
                "short_liq_2_5_usd": max(0.0, short_2_5_opt) if short_2_5_opt is not None else 0.0,
                "nearest_long_dist_pct": near_l,
                "nearest_short_dist_pct": near_s,
                "cascade_bias": as_float(ev.get("cascade_bias"), 0.0),
                "source": "hl_onchain_events",
                "observed_at_ms": row_ts,
            }
        )
    return obs_ms, out


def _resolve_reserve_sweep_config(
    state_dir: Path, cfg: MicroAlphaPaperConfig, *, has_open_positions: bool = True
) -> tuple[bool, float]:
    """Resolve Tier-0 idle-cash reserve sweep toggle and live benchmark APR (%)."""
    enabled = (
        bool(cfg.reserve_sweep_enabled)
        if cfg.reserve_sweep_enabled is not None
        else ((cfg.idle_cash_lending_apr_pct > 0.0) or (not has_open_positions))
    )
    if not enabled:
        return False, 0.0
    fallback = cfg.idle_cash_lending_apr_pct if cfg.idle_cash_lending_apr_pct > 0.0 else 10.42
    if cfg.use_live_reserve_benchmark:
        parent = state_dir.parent
        eff_root = (
            parent.parent
            if (
                parent.name == "paper"
                and not (parent / "hl_hyperevm_defi").exists()
                and not (parent / "hl_hyperevm_yield_stack").exists()
            )
            else parent
        )
        tier0_apr, _hlp_apr, _bench = resolve_live_reserve_benchmark_apr(
            eff_root,
            default_tier0_apr_pct=fallback,
        )
        return True, round(max(0.0, float(tier0_apr)), 4)
    return True, round(max(0.0, float(fallback)), 4)


def _compute_locked_margin_usd(
    positions: dict[str, dict[str, Any]],
    settlement_positions: dict[str, dict[str, Any]],
    cfg: MicroAlphaPaperConfig,
) -> float:
    """Compute conservative margin locked across open/resting H2 bounce & beta-hedged :00 settlement legs."""
    margin_ratio = max(0.05, min(1.0, as_float(cfg.settlement_margin_ratio, 0.25)))
    bounce_ratio = max(
        0.05,
        min(
            1.0,
            as_float(
                cfg.bounce_margin_ratio if cfg.bounce_margin_ratio is not None else cfg.settlement_margin_ratio,
                margin_ratio,
            ),
        ),
    )
    locked = 0.0
    for pos in positions.values():
        if not isinstance(pos, dict):
            continue
        status = pos.get("status")
        if status == "open":
            m = as_float(pos.get("margin_locked_usd"), 0.0)
            locked += m if m > 0.0 else max(0.0, as_float(pos.get("notional_usd"))) * bounce_ratio
        elif status == "resting_alo":
            m = as_float(pos.get("margin_locked_usd"), 0.0)
            if m > 0.0:
                locked += m
    for spos in settlement_positions.values():
        if not isinstance(spos, dict):
            continue
        m = as_float(spos.get("margin_locked_usd"), 0.0)
        if m > 0.0:
            locked += m
        else:
            ntl = max(0.0, as_float(spos.get("notional_usd")))
            h_ntl = max(0.0, as_float(spos.get("hedge_notional_usd"))) if bool(spos.get("beta_hedged", False)) else 0.0
            locked += (ntl + h_ntl) * margin_ratio
    return round(locked, 4)


def compute_sharpe_ex_outliers(returns_bps: list[float]) -> float:
    """Compute per-trade Sharpe ratio after trimming top/bottom 5% outlier trades."""
    vals = sorted(float(x) for x in returns_bps if opt_finite_float(x) is not None)
    if len(vals) < 5:
        return 0.0
    k = max(1, int(len(vals) * 0.05))
    trimmed = vals[k : len(vals) - k]
    if len(trimmed) < 3:
        return 0.0
    mean_r = sum(trimmed) / len(trimmed)
    var_r = sum((x - mean_r) ** 2 for x in trimmed) / (len(trimmed) - 1)
    std_r = math.sqrt(var_r)
    if not math.isfinite(std_r) or std_r <= 1e-9:
        return 0.0
    res = mean_r / std_r
    return round(res, 4) if math.isfinite(res) else 0.0


def build_summary(state: dict[str, Any]) -> dict[str, Any]:
    """Build the standardized Autopilot/API/metrics summary dict."""
    start_cap = max(as_float(state.get("starting_capital_usd"), 1.0), 1e-9)
    equity = as_float(state.get("equity_usd"), start_cap)
    net_pnl = equity - start_cap
    ret_pct = (net_pnl / start_cap) * 100.0
    raw_pos = state.get("positions")
    positions = raw_pos if isinstance(raw_pos, dict) else {}
    raw_spos = state.get("settlement_positions")
    settlement_positions = raw_spos if isinstance(raw_spos, dict) else {}
    open_filled = [p for p in positions.values() if isinstance(p, dict) and p.get("status") == "open"]
    gross_notional = sum(max(0.0, as_float(p.get("notional_usd"))) for p in open_filled) + sum(
        max(0.0, as_float(p.get("notional_usd"))) for p in settlement_positions.values() if isinstance(p, dict)
    )
    leverage = gross_notional / max(equity, 1.0)
    idle_yield = max(0.0, as_float(state.get("cum_idle_yield_usd"), as_float(state.get("reserve_yield_usd"), 0.0)))
    closed_cnt = max(
        0,
        _int_safe(
            state.get("closed_trades_count"),
            _int_safe(state.get("settlement_trades_count"), 0) + _int_safe(state.get("bounce_trades_count"), 0),
        ),
    )
    raw_rets = state.get("closed_trade_returns_bps")
    clean_rets = (
        [float(x) for x in raw_rets if opt_finite_float(x) is not None]
        if isinstance(raw_rets, list)
        else []
    )
    sharpe_ex = as_float(
        state.get("sharpe_ex_outliers"),
        compute_sharpe_ex_outliers(clean_rets),
    )
    return {
        "equity_usd": round(equity, 4),
        "starting_capital_usd": round(start_cap, 4),
        "return_pct": round(ret_pct, 4),
        "net_pnl_usd": round(net_pnl, 4),
        "funding_pnl_usd": round(as_float(state.get("cum_funding_usd")), 4),
        "settlement_price_pnl_usd": round(as_float(state.get("cum_settlement_price_pnl_usd")), 4),
        "bounce_pnl_usd": round(as_float(state.get("cum_bounce_pnl_usd")), 4),
        "settlement_capture_usd": round(as_float(state.get("cum_settlement_capture_usd")), 4),
        "hedge_pnl_usd": round(as_float(state.get("cum_hedge_pnl_usd")), 4),
        "avg_unhedged_beta_usd": round(max(0.0, as_float(state.get("avg_unhedged_beta_usd"), 0.0)), 4),
        "costs_usd": round(as_float(state.get("cum_costs_usd")), 4),
        "idle_cash_usd": round(max(0.0, as_float(state.get("idle_cash_usd"), equity)), 2),
        "reserve_yield_usd": round(idle_yield, 4),
        "idle_cash_yield_usd": round(idle_yield, 4),
        "reserve_apr_pct": round(max(0.0, as_float(state.get("reserve_apr_pct"), as_float(state.get("treasury_lending_apr_pct"), 0.0))), 2),
        "reserve_sweep_enabled": bool(state.get("reserve_sweep_enabled", False)),
        "open_positions": len(positions) + len(settlement_positions),
        "leverage": round(leverage, 4),
        "max_dd_pct": round(as_float(state.get("max_dd_pct")), 4),
        "current_dd_pct": round(as_float(state.get("current_dd_pct")), 4),
        "share_price": round(equity / start_cap, 6),
        "nav_guard_active": bool(state.get("nav_guard_triggered", False)),
        "closed_trades_count": closed_cnt,
        "sharpe_ex_outliers": round(sharpe_ex, 4),
    }


def detect_h2_bounce_setup(
    cluster: CoinLiquidationCluster | dict[str, Any],
    cfg: MicroAlphaPaperConfig,
) -> dict[str, Any] | None:
    """Detect an asymmetric >= $25M liquidation wall within 3% of mark and compute ALO bounce levels."""
    cluster_d = _to_dict(cluster)
    coin = str(cluster_d.get("coin") or "").strip().upper()
    mark_px = as_float(cluster_d.get("mark_px"))
    if not coin or mark_px <= 0.0:
        return None

    long_dist = opt_finite_float(cluster_d.get("nearest_long_dist_pct"))
    short_dist = opt_finite_float(cluster_d.get("nearest_short_dist_pct"))

    long_in_range = long_dist is None or abs(long_dist) <= cfg.h2_max_wall_dist_pct
    short_in_range = short_dist is None or abs(short_dist) <= cfg.h2_max_wall_dist_pct

    long_wall = (as_float(cluster_d.get("long_liq_0_2_usd")) + as_float(cluster_d.get("long_liq_2_5_usd"))) if long_in_range else 0.0
    short_wall = (as_float(cluster_d.get("short_liq_0_2_usd")) + as_float(cluster_d.get("short_liq_2_5_usd"))) if short_in_range else 0.0

    offset_pct = min(cfg.h2_bounce_offset_max_pct, max(cfg.h2_bounce_offset_min_pct, cfg.h2_default_offset_pct))

    # Downside long-liq wall -> place passive ALO long bounce order -1.5%..-3.5% beyond the wall
    if long_wall >= cfg.h2_min_wall_usd and long_wall >= cfg.h2_min_asymmetry_ratio * max(short_wall, 1.0):
        wall_dist = min(cfg.h2_max_wall_dist_pct, abs(long_dist) if long_dist is not None else 1.5)
        limit_px = mark_px * (1.0 - (wall_dist + offset_pct) / 100.0)
        return {
            "coin": coin,
            "side": "long",
            "wall_usd": round(long_wall, 2),
            "wall_dist_pct": round(wall_dist, 3),
            "bounce_offset_pct": round(offset_pct, 3),
            "mark_px": mark_px,
            "limit_px": round(limit_px, 6),
            "tp_px": round(limit_px * (1.0 + cfg.h2_take_profit_bps * 1e-4), 6),
            "sl_px": round(limit_px * (1.0 - cfg.h2_stop_loss_bps * 1e-4), 6),
        }

    # Upside short-liq wall -> place passive ALO short bounce order +1.5%..+3.5% beyond the wall
    if short_wall >= cfg.h2_min_wall_usd and short_wall >= cfg.h2_min_asymmetry_ratio * max(long_wall, 1.0):
        wall_dist = min(cfg.h2_max_wall_dist_pct, abs(short_dist) if short_dist is not None else 1.5)
        limit_px = mark_px * (1.0 + (wall_dist + offset_pct) / 100.0)
        return {
            "coin": coin,
            "side": "short",
            "wall_usd": round(short_wall, 2),
            "wall_dist_pct": round(wall_dist, 3),
            "bounce_offset_pct": round(offset_pct, 3),
            "mark_px": mark_px,
            "limit_px": round(limit_px, 6),
            "tp_px": round(limit_px * (1.0 - cfg.h2_take_profit_bps * 1e-4), 6),
            "sl_px": round(limit_px * (1.0 + cfg.h2_stop_loss_bps * 1e-4), 6),
        }

    return None


def _update_dd_and_leverage(state: dict[str, Any]) -> None:
    raw_pos = state.get("positions")
    positions = raw_pos if isinstance(raw_pos, dict) else {}
    raw_spos = state.get("settlement_positions")
    settlement_positions = raw_spos if isinstance(raw_spos, dict) else {}
    equity = as_float(state.get("equity_usd"), 0.0)
    gross_notional = sum(
        max(0.0, as_float(p.get("notional_usd"))) for p in positions.values() if isinstance(p, dict) and p.get("status") == "open"
    ) + sum(max(0.0, as_float(p.get("notional_usd"))) for p in settlement_positions.values() if isinstance(p, dict))
    state["gross_notional_usd"] = round(gross_notional, 2)
    state["gross_leverage"] = round(gross_notional / max(equity, 1.0), 4)

    hwm = max(as_float(state.get("hwm_equity_usd"), equity), equity)
    state["hwm_equity_usd"] = round(hwm, 4)
    cur_dd = max(0.0, (hwm - equity) / hwm * 100.0) if hwm > 0.0 else 0.0
    state["current_dd_pct"] = round(cur_dd, 4)
    state["max_dd_pct"] = round(max(as_float(state.get("max_dd_pct")), cur_dd), 4)


def compute_beta_and_residual_vol_18m_bps(
    coin_rets: dict[int, float],
    hedge_rets: dict[int, float],
    *,
    bar_minutes: float = 60.0,
    horizon_minutes: float = 18.0,
    min_samples: int = 24,
    hedged: bool = True,
) -> tuple[float | None, float | None]:
    """Compute OLS beta vs hedge coin and 18-minute empirical exposure volatility (bps).

    When ``hedged=True`` (default), returns ``(clamped_beta, residual_vol_18m_bps)`` where
    volatility is measured on ``r_coin - beta * r_hedge``; preserves non-positive empirical
    ``raw_beta`` so ``run_micro_alpha_paper_tick`` fails closed instead of falling back to
    ``default_beta=1.0``. When ``hedged=False`` (``--no-beta-hedge``), measures the actual
    unhedged 18-minute volatility of ``r_coin`` so sizing and SNR gates reflect true risk.
    """
    req_n = max(2, int(min_samples))
    scale_horizon = math.sqrt(max(1.0, float(horizon_minutes)) / max(1.0, float(bar_minutes)))
    common_ts = sorted(set(coin_rets.keys()) & set(hedge_rets.keys()))
    raw_beta: float | None = None
    clamped_beta: float | None = None
    xs: list[float] = []
    ys: list[float] = []
    if len(common_ts) >= req_n:
        xs = [float(hedge_rets[t]) for t in common_ts]
        ys = [float(coin_rets[t]) for t in common_ts]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        var_x = sum((x - mx) ** 2 for x in xs)
        if var_x > 1e-12 and math.isfinite(var_x):
            cov_xy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
            cand_beta = cov_xy / var_x
            if math.isfinite(cand_beta):
                raw_beta = cand_beta
                if raw_beta > 0.0:
                    clamped_beta = round(max(0.5, min(2.5, raw_beta)), 4)

    if not hedged:
        if len(coin_rets) < req_n:
            return (clamped_beta if clamped_beta is not None else (round(raw_beta, 4) if raw_beta is not None else None)), None
        vals = [float(coin_rets[t]) for t in sorted(coin_rets.keys())]
        m_v = sum(vals) / len(vals)
        var_v = sum((v - m_v) ** 2 for v in vals) / max(1, len(vals) - 1)
        out_beta = clamped_beta if clamped_beta is not None else (round(raw_beta, 4) if raw_beta is not None else None)
        if not math.isfinite(var_v) or var_v <= 0.0:
            return out_beta, None
        uvol_bps = round(math.sqrt(var_v) * scale_horizon * 1e4, 2)
        return out_beta, (uvol_bps if (math.isfinite(uvol_bps) and uvol_bps > 0.0) else None)

    if raw_beta is None:
        return None, None
    if raw_beta <= 0.0:
        return round(raw_beta, 4), None
    assert clamped_beta is not None
    resids = [y - clamped_beta * x for x, y in zip(xs, ys, strict=True)]
    m_res = sum(resids) / len(resids)
    var_res = sum((e - m_res) ** 2 for e in resids) / max(1, len(resids) - 1)
    if not math.isfinite(var_res) or var_res <= 0.0:
        return clamped_beta, None
    rvol_bps = round(math.sqrt(var_res) * scale_horizon * 1e4, 2)
    return clamped_beta, (rvol_bps if (math.isfinite(rvol_bps) and rvol_bps > 0.0) else None)


def compute_settlement_residual_vol_scale(
    residual_vol_18m_bps: float | None,
    cfg: MicroAlphaPaperConfig,
) -> float:
    """Scale ``:00`` settlement notional inversely to 18-minute hedged residual volatility."""
    if not cfg.settlement_enable_residual_vol_sizing:
        return 1.0
    lo = max(0.05, min(1.0, as_float(cfg.settlement_min_vol_scale, 0.25)))
    hi = max(lo, as_float(cfg.settlement_max_vol_scale, 1.0))
    if residual_vol_18m_bps is None or not math.isfinite(residual_vol_18m_bps) or residual_vol_18m_bps <= 1e-8:
        return round(lo, 4)
    target = as_float(cfg.settlement_target_residual_vol_18m_bps, 35.0)
    if target <= 0.0:
        return 1.0
    return round(max(lo, min(hi, target / float(residual_vol_18m_bps))), 4)


def run_micro_alpha_paper_tick(
    *,
    state_dir: Path,
    cfg: MicroAlphaPaperConfig = MicroAlphaPaperConfig(),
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
        1.0,
        float(
            min_adaptive_clip_usd
            if min_adaptive_clip_usd is not None
            else cfg.min_adaptive_clip_usd
        ),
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

    snap_obs_ms, clusters, funding_micro = _load_snapshot(snapshot, snapshot_path, state_dir)
    if snapshot is None or onchain_snapshot_path is not None:
        oc_obs_ms, oc_clusters = _load_onchain_h2_clusters(
            state_dir,
            onchain_snapshot_path=onchain_snapshot_path,
            now_ms=ts_ms,
        )
        if oc_clusters:
            merged_clusters: dict[str, dict[str, Any]] = {}
            for c_row in clusters:
                c_u = str(c_row.get("coin") or "").strip().upper()
                if c_u:
                    merged_clusters[c_u] = dict(c_row)
            for oc_row in oc_clusters:
                c_u = str(oc_row.get("coin") or "").strip().upper()
                if not c_u:
                    continue
                if c_u not in merged_clusters or oc_obs_ms >= snap_obs_ms:
                    merged_clusters[c_u] = dict(oc_row)
            clusters = list(merged_clusters.values())
    candle_range_by_coin: dict[str, tuple[float, float]] = {}
    if isinstance(live_candle_ranges, dict):
        for cr_coin, cr_val in live_candle_ranges.items():
            c_u = str(cr_coin or "").strip().upper()
            if c_u and isinstance(cr_val, (tuple, list)) and len(cr_val) >= 2:
                lo_v = opt_finite_float(cr_val[0])
                hi_v = opt_finite_float(cr_val[1])
                if lo_v is not None and hi_v is not None and lo_v > 0.0 and hi_v >= lo_v:
                    candle_range_by_coin[c_u] = (lo_v, hi_v)
    live_micro_coins: set[str] = set()
    if isinstance(live_funding_micro_rows, list) and live_funding_micro_rows:
        merged_micro: dict[str, dict[str, Any]] = {}
        for f_row in funding_micro:
            if isinstance(f_row, dict):
                c_u = str(f_row.get("coin") or "").strip().upper()
                if c_u:
                    merged_micro[c_u] = dict(f_row)
        for lr in live_funding_micro_rows:
            if isinstance(lr, dict):
                c_u = str(lr.get("coin") or "").strip().upper()
                if c_u:
                    merged_micro[c_u] = dict(lr)
                    live_micro_coins.add(c_u)
        if live_micro_coins:
            funding_micro = list(merged_micro.values())
    has_live_micro_rows = bool(live_micro_coins)
    live_oi_map: dict[str, float] = {}
    if isinstance(live_oi_usd, dict):
        for k, v in live_oi_usd.items():
            c_u = str(k or "").strip().upper()
            fv = opt_finite_float(v)
            if c_u and fv is not None and fv > 0.0:
                live_oi_map[c_u] = fv
    live_bbo_map: dict[str, float] = {}
    if isinstance(live_bbo_spread_bps, dict):
        for k, v in live_bbo_spread_bps.items():
            c_u = str(k or "").strip().upper()
            fv = opt_finite_float(v)
            if c_u and fv is not None and fv >= 0.0:
                live_bbo_map[c_u] = fv
    live_impact_map: dict[str, float] = {}
    if isinstance(live_impact_spread_bps, dict):
        for k, v in live_impact_spread_bps.items():
            c_u = str(k or "").strip().upper()
            fv = opt_finite_float(v)
            if c_u and fv is not None and fv >= 0.0:
                live_impact_map[c_u] = fv
    live_bbo_source_map: dict[str, str] = {}
    if isinstance(live_bbo_source_by_coin, dict):
        for k, v in live_bbo_source_by_coin.items():
            c_u = str(k or "").strip().upper()
            sv = str(v or "").strip()
            if c_u and sv:
                live_bbo_source_map[c_u] = sv
    mark_by_coin: dict[str, float] = {}
    cluster_by_coin: dict[str, dict[str, Any]] = {}
    for c in clusters:
        coin = str(c.get("coin") or "").strip().upper()
        px = as_float(c.get("mark_px"))
        if coin:
            cluster_by_coin[coin] = c
            if px > 0.0:
                mark_by_coin[coin] = px
    for f_row in funding_micro:
        coin = str(f_row.get("coin") or "").strip().upper()
        px = as_float(f_row.get("mark_px"))
        if coin and px > 0.0 and coin not in mark_by_coin:
            mark_by_coin[coin] = px
    has_live_marks = False
    live_mark_coins: set[str] = set()
    if isinstance(live_marks, dict):
        for lm_coin, lm_px in live_marks.items():
            c_u = str(lm_coin or "").strip().upper()
            px_v = as_float(lm_px)
            if c_u and px_v > 0.0:
                mark_by_coin[c_u] = px_v
                live_mark_coins.add(c_u)
                has_live_marks = True

    snap_funding_bps_by_coin: dict[str, float] = {}
    for f_row in funding_micro:
        c_u = str(f_row.get("coin") or "").strip().upper()
        if c_u and f_row.get("funding_hourly_bps") is not None:
            snap_funding_bps_by_coin[c_u] = as_float(f_row.get("funding_hourly_bps"))
    has_live_funding = False
    live_funding_map: dict[str, float] = {}
    if isinstance(live_funding_hourly_bps, dict):
        for lf_coin, lf_bps in live_funding_hourly_bps.items():
            c_u = str(lf_coin or "").strip().upper()
            f_val = opt_finite_float(lf_bps)
            if c_u and f_val is not None:
                live_funding_map[c_u] = f_val
                has_live_funding = True
    # Entry funding map merges empirical snapshot with pre-:00 live metaAndAssetCtxs funding;
    # post-:00 settlement exits NEVER use live_funding_map (which reflects the new hour's rate).
    entry_funding_bps_by_coin: dict[str, float] = {**snap_funding_bps_by_coin, **live_funding_map}
    settled_funding_map: dict[str, float] = {}
    if isinstance(settled_funding_hourly_bps, dict):
        for sf_coin, sf_bps in settled_funding_hourly_bps.items():
            c_u = str(sf_coin or "").strip().upper()
            sf_val = opt_finite_float(sf_bps)
            if c_u and sf_val is not None:
                settled_funding_map[c_u] = sf_val

    dt_cap_h = 168.0 if state.get("nav_guard_pending_ms") else 24.0
    dt_hours = max(0.0, min(dt_cap_h, (ts_ms - prev_ms) / 3_600_000.0)) if prev_ms > 0 else 0.0

    raw_positions = state.get("positions")
    positions: dict[str, dict[str, Any]] = (
        {str(k): _sanitize_bounce_position(v, cfg) for k, v in raw_positions.items() if isinstance(v, dict)}
        if isinstance(raw_positions, dict)
        else {}
    )
    positions_backup = {k: dict(v) for k, v in positions.items()}
    raw_settlement = state.get("settlement_positions")
    settlement_positions: dict[str, dict[str, Any]] = (
        {str(k): _sanitize_settlement_position(v, cfg) for k, v in raw_settlement.items() if isinstance(v, dict)}
        if isinstance(raw_settlement, dict)
        else {}
    )
    settlement_backup = {k: dict(v) for k, v in settlement_positions.items()}
    coin_loss_cooldowns = {
        str(k).strip().upper(): _int_safe(v, 0)
        for k, v in (state.get("coin_loss_cooldown_until_ms") or {}).items()
        if str(k).strip() and _int_safe(v, 0) > ts_ms
    }
    coin_loss_cooldowns_backup = dict(coin_loss_cooldowns)
    raw_seen = state.get("seen_settlement_keys")
    seen_settlements: list[str] = [str(k) for k in raw_seen if isinstance(k, str)] if isinstance(raw_seen, list) else []
    seen_settlement_set: set[str] = set(seen_settlements)
    prev_snap_obs_ms = max(0, _int_safe(state.get("snapshot_observed_at_ms"), 0))
    fresh_snapshot = snap_obs_ms > prev_snap_obs_ms or prev_snap_obs_ms == 0

    # Tier-0 idle cash reserve sweep accrual (idempotent via last_idle_accrual_ms)
    has_open = bool((state.get("positions") or {}) or (state.get("settlement_positions") or {}))
    reserve_sweep_enabled, reserve_apr_pct = _resolve_reserve_sweep_config(state_dir, cfg, has_open_positions=has_open)
    prev_equity_start = as_float(state.get("equity_usd"), cfg.starting_capital_usd)
    prev_swept = max(0.0, as_float(state.get("swept_treasury_usd"), as_float(state.get("pooled_treasury_usd"), 0.0)))
    locked_start = _compute_locked_margin_usd(positions, settlement_positions, cfg)
    open_cnt_start = sum(1 for p in positions.values() if p.get("status") == "open") + len(settlement_positions)
    last_idle_ms = max(0, _int_safe(state.get("last_idle_accrual_ms"), prev_ms)) or prev_ms
    idle_dt_hours = (
        max(0.0, min(dt_cap_h, (ts_ms - last_idle_ms) / 3_600_000.0))
        if (last_idle_ms > 0 and ts_ms > last_idle_ms)
        else 0.0
    )
    pre_sweep = compute_treasury_auto_sweep(
        prev_equity_start,
        locked_start,
        open_cnt_start,
        margin_buffer_share=cfg.margin_buffer_share,
        prev_swept_treasury_usd=prev_swept,
        lending_apr_pct=reserve_apr_pct,
        dt_hours=idle_dt_hours,
        accrue_yield=(reserve_sweep_enabled and idle_dt_hours > 0.0 and reserve_apr_pct > 0.0),
    )
    tick_reserve_yield_usd = pre_sweep.tick_idle_yield_usd if reserve_sweep_enabled else 0.0

    tick_funding_usd = 0.0
    tick_settlement_price_pnl_usd = 0.0
    tick_settlement_capture_usd = 0.0
    tick_hedge_pnl_usd = 0.0
    tick_bounce_pnl_usd = 0.0
    tick_costs_usd = 0.0
    trade_rows: list[dict[str, Any]] = []
    settlement_trades = 0
    settlement_opened = 0
    bounce_opened = 0
    bounce_closed = 0
    closed_this_tick: set[str] = set()
    closed_unhedged_betas: list[float] = []
    closed_returns_bps: list[float] = list(state.get("closed_trade_returns_bps") or [])
    closed_returns_backup: list[float] = list(closed_returns_bps)
    eff_settlement_maker_one_way_bps = (
        min(float(cfg.maker_fee_bps), 0.5 * float(cfg.settlement_alo_rt_cost_bps))
        if (cfg.settlement_use_maker_alo and cfg.settlement_alo_rt_cost_bps > 0.0)
        else float(cfg.maker_fee_bps)
    )

    micro_by_coin: dict[str, dict[str, Any]] = {
        str(r.get("coin") or "").strip().upper(): r
        for r in funding_micro
        if str(r.get("coin") or "").strip()
    }

    # 1. Process existing H2 bounce orders / positions (fill resting ALO, MTM open, TP/SL/time-stop)
    for coin, pos in list(positions.items()):
        mark_px = mark_by_coin.get(coin)
        pos["hours_held"] = round(as_float(pos.get("hours_held")) + dt_hours, 2)
        if mark_px is None or mark_px <= 0.0:
            continue

        side = str(pos.get("side") or "long")
        side_sign = 1.0 if side == "long" else -1.0
        limit_px = as_float(pos.get("limit_px"))
        notional = as_float(pos.get("notional_usd"), cfg.bounce_slot_notional_usd)

        if pos.get("status") == "resting_alo":
            c_range = candle_range_by_coin.get(coin)
            eff_low = min(mark_px, c_range[0]) if c_range is not None else mark_px
            eff_high = max(mark_px, c_range[1]) if c_range is not None else mark_px
            filled = (side == "long" and eff_low <= limit_px) or (side == "short" and eff_high >= limit_px)
            if filled:
                entry_fee = notional * cfg.maker_fee_bps * 1e-4
                tick_costs_usd += entry_fee
                qty = notional / limit_px if limit_px > 0 else 0.0
                mtm = side_sign * qty * (mark_px - limit_px)
                tick_bounce_pnl_usd += mtm
                bounce_mr = max(
                    0.05,
                    min(
                        1.0,
                        as_float(
                            cfg.bounce_margin_ratio
                            if cfg.bounce_margin_ratio is not None
                            else cfg.settlement_margin_ratio,
                            0.25,
                        ),
                    ),
                )
                pos["status"] = "open"
                pos["entry_px"] = limit_px
                pos["last_px"] = mark_px
                pos["qty"] = round(qty, 8)
                pos["margin_locked_usd"] = round(notional * bounce_mr, 2)
                pos["cum_pnl_usd"] = round(mtm, 4)
                pos["cum_cost_usd"] = round(entry_fee, 4)
                pos["net_pnl_usd"] = round(mtm - entry_fee, 4)
                trade_rows.append(
                    {
                        "ts_ms": ts_ms,
                        "sleeve": "h2_bounce",
                        "action": "FILL",
                        "coin": coin,
                        "side": side,
                        "notional_usd": notional,
                        "price": limit_px,
                        "cost_usd": round(entry_fee, 4),
                        "net_pnl_usd": round(mtm - entry_fee, 4),
                        "reason": "alo_wall_bounce_wick_fill" if (c_range is not None and not ((side == "long" and mark_px <= limit_px) or (side == "short" and mark_px >= limit_px))) else "alo_wall_bounce_fill",
                    }
                )
        elif pos.get("status") == "open":
            prev_px = as_float(pos.get("last_px"), as_float(pos.get("entry_px"), mark_px))
            qty = as_float(pos.get("qty"), notional / prev_px if prev_px > 0 else 0.0)
            mtm_delta = side_sign * qty * (mark_px - prev_px)
            tick_bounce_pnl_usd += mtm_delta
            pos["last_px"] = mark_px
            pos["cum_pnl_usd"] = round(as_float(pos.get("cum_pnl_usd")) + mtm_delta, 4)
            pos["net_pnl_usd"] = round(as_float(pos.get("cum_pnl_usd")) - as_float(pos.get("cum_cost_usd")), 4)

    # 2. :00 Settlement sleeve — signal selection from historical study, realized PnL from subsequent mark + funding
    eff_max_hold_min = (
        min(30.0, cfg.settlement_max_hold_minutes)
        if (cfg.enforce_settlement_entry_window and cfg.settlement_max_hold_minutes > 0.0)
        else (30.0 if cfg.enforce_settlement_entry_window else cfg.settlement_max_hold_minutes)
    )
    eff_post_hour_max_min = (
        min(20.0, cfg.settlement_post_hour_max_minutes)
        if (cfg.enforce_settlement_entry_window and cfg.settlement_post_hour_max_minutes > 0.0)
        else (20.0 if cfg.enforce_settlement_entry_window else cfg.settlement_post_hour_max_minutes)
    )
    min_post_close_min = (
        max(1.0, float(cfg.settlement_min_post_hour_close_minutes))
        if cfg.settlement_min_post_hour_close_minutes > 0.0
        else 1.0
    )

    for coin, spos in list(settlement_positions.items()):
        opened_snap = max(0, _int_safe(spos.get("opened_snap_ms"), 0))
        opened_ms = max(0, _int_safe(spos.get("opened_ms"), 0))
        exit_horizon_min = max(1, _int_safe(spos.get("exit_horizon_min"), 5))
        elapsed_min = ((ts_ms - opened_ms) / 60_000.0) if opened_ms > 0 else float(exit_horizon_min)
        crossed_settlement = (ts_ms // 3_600_000) > (opened_ms // 3_600_000) if opened_ms > 0 else True
        s_hour_ms_chk = max(0, _int_safe(spos.get("settlement_hour_ms"), 0))
        if crossed_settlement:
            if s_hour_ms_chk > opened_ms and s_hour_ms_chk > 0:
                target_settle_ms = s_hour_ms_chk
            elif opened_ms > 0:
                target_settle_ms = ((opened_ms // 3_600_000) + 1) * 3_600_000
            elif s_hour_ms_chk > 0:
                target_settle_ms = s_hour_ms_chk
            else:
                target_settle_ms = (ts_ms // 3_600_000) * 3_600_000
            min_after_hour = max(0.0, (ts_ms - target_settle_ms) / 60_000.0)
        else:
            min_after_hour = 0.0
        post_hour_expired = (
            eff_post_hour_max_min > 0.0
            and crossed_settlement
            and min_after_hour >= min_post_close_min
        )
        timed_out = (
            (eff_max_hold_min > 0.0 and elapsed_min >= eff_max_hold_min)
            or (
                eff_post_hour_max_min > 0.0
                and crossed_settlement
                and min_after_hour >= eff_post_hour_max_min
            )
        )
        # Never soft-close a pre-settlement position before it crosses the :00:00 funding boundary,
        # and when an explicit post-:00 close floor (e.g. 10m) is configured, hold through the
        # target window unless the hard timeout or dynamic stop-loss has fired.
        live_exit_px = mark_by_coin.get(coin)
        stop_loss_triggered = False
        stop_loss_detail = ""
        fresh_stop_obs = (
            (snap_obs_ms > opened_snap and opened_snap > 0)
            or (fresh_snapshot and ts_ms > opened_ms)
            or (has_live_marks and ts_ms > opened_ms and coin in live_mark_coins)
        )
        if fresh_stop_obs and live_exit_px is not None and live_exit_px > 0.0:
            sl_entry_px = as_float(spos.get("entry_mark_px"))
            sl_ntl = as_float(spos.get("notional_usd"), cfg.settlement_slot_notional_usd)
            if sl_entry_px > 0.0 and sl_ntl > 0.0:
                sl_side_sgn = -1.0 if str(spos.get("side") or "short") == "short" else 1.0
                sl_price_pnl = sl_side_sgn * (sl_ntl / sl_entry_px) * (live_exit_px - sl_entry_px)
                sl_hedge_pnl = 0.0
                sl_h_ntl = as_float(spos.get("hedge_notional_usd"))
                sl_h_epx = as_float(spos.get("hedge_entry_px"))
                if bool(spos.get("beta_hedged", False)) and sl_h_ntl > 0.0 and sl_h_epx > 0.0:
                    sl_h_coin = str(spos.get("hedge_coin") or cfg.settlement_hedge_coin).strip().upper()
                    sl_h_px = as_float(mark_by_coin.get(sl_h_coin), sl_h_epx)
                    sl_hedge_pnl = (-sl_side_sgn) * (sl_h_ntl / sl_h_epx) * (sl_h_px - sl_h_epx)
                sl_fee_bps = eff_settlement_maker_one_way_bps if cfg.settlement_use_maker_alo else cfg.taker_fee_bps
                sl_exit_fee = (sl_ntl + (sl_h_ntl if bool(spos.get("beta_hedged", False)) else 0.0)) * sl_fee_bps * 1e-4
                sl_entry_fee = as_float(spos.get("entry_fee_usd"), sl_exit_fee)
                sl_fund_usd = 0.0
                sl_hedge_fund_usd = 0.0
                if crossed_settlement:
                    sl_fund_bps = as_float(
                        settled_funding_map.get(coin),
                        as_float(spos.get("funding_hourly_bps"), as_float(snap_funding_bps_by_coin.get(coin), 0.0)),
                    )
                    sl_fund_usd = (-sl_side_sgn) * sl_ntl * (sl_fund_bps * 1e-4)
                    if bool(spos.get("beta_hedged", False)) and sl_h_ntl > 0.0 and sl_h_epx > 0.0:
                        sl_h_coin = str(spos.get("hedge_coin") or cfg.settlement_hedge_coin).strip().upper()
                        if sl_h_coin in settled_funding_map:
                            sl_h_fund_bps = settled_funding_map[sl_h_coin]
                        elif spos.get("hedge_funding_hourly_bps") is not None:
                            sl_h_fund_bps = as_float(spos.get("hedge_funding_hourly_bps"), 0.0)
                        else:
                            sl_h_fund_bps = as_float(snap_funding_bps_by_coin.get(sl_h_coin), 0.0)
                        sl_hedge_fund_usd = sl_side_sgn * sl_h_ntl * (sl_h_fund_bps * 1e-4)
                cur_net_bps = ((sl_fund_usd + sl_hedge_fund_usd + sl_price_pnl + sl_hedge_pnl - sl_entry_fee - sl_exit_fee) / sl_ntl) * 1e4
                rvol_pos = opt_finite_float(spos.get("residual_vol_18m_bps"))
                rvol_sl = (
                    max(15.0, float(cfg.settlement_stop_loss_rvol_mult) * float(rvol_pos))
                    if (cfg.settlement_stop_loss_rvol_mult > 0.0 and rvol_pos is not None and rvol_pos > 0.0)
                    else 0.0
                )
                hard_sl = max(0.0, float(cfg.settlement_stop_loss_bps))
                dyn_sl_bps = min(hard_sl, rvol_sl) if (hard_sl > 0.0 and rvol_sl > 0.0) else max(hard_sl, rvol_sl)
                if dyn_sl_bps > 0.0 and cur_net_bps <= -dyn_sl_bps:
                    stop_loss_triggered = True
                    stop_loss_detail = f"settlement_dynamic_stop_loss({cur_net_bps:+.1f}bps<=-{dyn_sl_bps:.1f}bps)"
        if not timed_out and not stop_loss_triggered:
            if (
                cfg.enforce_settlement_entry_window
                or cfg.settlement_min_post_hour_close_minutes > 0.0
            ) and not crossed_settlement:
                continue
            if (
                cfg.settlement_min_post_hour_close_minutes > 0.0
                and crossed_settlement
                and min_after_hour < cfg.settlement_min_post_hour_close_minutes
            ):
                continue
        exit_px = live_exit_px
        if exit_px is None or exit_px <= 0.0:
            if not timed_out:
                continue
            exit_px = as_float(spos.get("entry_mark_px"))
            if exit_px <= 0.0:
                continue
        if not timed_out and not post_hour_expired and not stop_loss_triggered:
            # Only settle against a newer observation (or live mark) after the selected exit horizon has elapsed
            if elapsed_min < float(exit_horizon_min):
                continue
            if not (
                (snap_obs_ms > opened_snap and opened_snap > 0)
                or (fresh_snapshot and ts_ms > opened_ms)
                or (has_live_marks and ts_ms > opened_ms)
            ):
                continue
        entry_px = as_float(spos.get("entry_mark_px"))
        notional = as_float(spos.get("notional_usd"), cfg.settlement_slot_notional_usd)
        side = str(spos.get("side") or "short")
        side_sign = -1.0 if side == "short" else 1.0
        qty = (notional / entry_px) if entry_px > 0.0 else 0.0
        price_pnl = side_sign * qty * (exit_px - entry_px)
        beta_val = as_float(spos.get("beta_value"), as_float(cfg.settlement_default_beta, 1.0))
        if beta_val <= 0.0:
            beta_val = 1.0
        is_hedged = bool(spos.get("beta_hedged", False))
        h_coin = str(spos.get("hedge_coin") or cfg.settlement_hedge_coin).strip().upper() if is_hedged else ""
        h_entry_px = as_float(spos.get("hedge_entry_px"))
        h_ntl = as_float(spos.get("hedge_notional_usd"))
        h_exit_px = as_float(mark_by_coin.get(h_coin), h_entry_px) if is_hedged else 0.0
        eff_exit_fee_bps = eff_settlement_maker_one_way_bps if cfg.settlement_use_maker_alo else cfg.taker_fee_bps
        hedge_pnl = 0.0
        hedge_exit_fee = 0.0
        hedge_funding_usd = 0.0
        if is_hedged and h_entry_px > 0.0 and h_exit_px > 0.0 and h_ntl > 0.0:
            hedge_sign = -side_sign
            hedge_pnl = hedge_sign * (h_ntl / h_entry_px) * (h_exit_px - h_entry_px)
            hedge_exit_fee = h_ntl * eff_exit_fee_bps * 1e-4
            if crossed_settlement:
                if h_coin in settled_funding_map:
                    h_fund_bps = settled_funding_map[h_coin]
                elif spos.get("hedge_funding_hourly_bps") is not None:
                    h_fund_bps = as_float(spos.get("hedge_funding_hourly_bps"), 0.0)
                else:
                    h_fund_bps = as_float(snap_funding_bps_by_coin.get(h_coin), 0.0)
                # Long hedge (+1) pays positive funding (-h_fund_bps); short hedge (-1) receives positive funding (+h_fund_bps)
                hedge_funding_usd = (-hedge_sign) * h_ntl * (h_fund_bps * 1e-4)

        primary_cur_val = notional * (exit_px / entry_px) if (entry_px > 0.0 and exit_px > 0.0) else notional
        if is_hedged and h_ntl > 0.0:
            hedge_cur_val = h_ntl * (h_exit_px / h_entry_px) if (h_entry_px > 0.0 and h_exit_px > 0.0) else h_ntl
            unhedged_open = abs(side_sign * notional * beta_val + (-side_sign) * h_ntl)
            unhedged_close = abs(side_sign * primary_cur_val * beta_val + (-side_sign) * hedge_cur_val)
        else:
            unhedged_open = abs(notional * beta_val)
            unhedged_close = abs(primary_cur_val * beta_val)
        avg_unhedged_beta_usd = round(0.5 * (unhedged_open + unhedged_close), 4)

        m_row = micro_by_coin.get(coin) or {}
        if coin in settled_funding_map:
            fund_bps = settled_funding_map[coin]
        elif spos.get("funding_hourly_bps") is not None:
            fund_bps = as_float(spos.get("funding_hourly_bps"))
        else:
            fund_bps = as_float(snap_funding_bps_by_coin.get(coin), as_float(m_row.get("funding_hourly_bps")))
        # Short receives positive funding; long receives negative funding, only when spanning :00 settlement boundary
        primary_funding_usd = ((-side_sign) * notional * (fund_bps * 1e-4)) if crossed_settlement else 0.0
        funding_usd = primary_funding_usd + hedge_funding_usd
        settlement_capture_usd = round(funding_usd, 4)
        exit_fee = notional * eff_exit_fee_bps * 1e-4 + hedge_exit_fee
        entry_fee_recorded = as_float(spos.get("entry_fee_usd"), exit_fee)
        rt_cost_usd = round(entry_fee_recorded + exit_fee, 4)
        close_net_pnl = round(funding_usd + price_pnl + hedge_pnl - exit_fee, 4)
        final_rt_net_pnl = round(funding_usd + price_pnl + hedge_pnl - exit_fee - entry_fee_recorded, 4)
        s_hour_ms = max(0, _int_safe(spos.get("settlement_hour_ms"), 0))
        if s_hour_ms <= 0 and opened_ms > 0:
            rem_o = opened_ms % 3_600_000
            s_hour_ms = opened_ms - rem_o if rem_o <= 1_800_000 else opened_ms + (3_600_000 - rem_o)
        target_ev_str = str(spos.get("target_event_ts") or "") or (
            datetime.fromtimestamp(s_hour_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            if s_hour_ms > 0
            else None
        )
        opened_lag = opt_finite_float(spos.get("opened_lag_sec"))
        if opened_lag is None and opened_ms > 0 and s_hour_ms > 0:
            opened_lag = round((opened_ms - s_hour_ms) / 1000.0, 1)

        # Separate pure funding coupons from directional settlement price + hedge PnL so
        # cum_funding_usd / funding_pnl_usd strictly reflects settled funding cashflows.
        tick_funding_usd += funding_usd
        tick_settlement_price_pnl_usd += price_pnl + hedge_pnl
        tick_settlement_capture_usd += settlement_capture_usd
        tick_hedge_pnl_usd += hedge_pnl
        tick_costs_usd += exit_fee
        settlement_trades += 1
        closed_unhedged_betas.append(avg_unhedged_beta_usd)
        if notional > 0.0:
            closed_returns_bps.append(round((final_rt_net_pnl / notional) * 1e4, 4))
        finalize_closed_position_timeline(
            state_dir,
            strategy_id="micro_alpha_paper",
            pair=coin,
            pos=spos,
            ts_ms=ts_ms,
            exit_reason=stop_loss_detail if stop_loss_triggered else "settlement_exit",
            spot_1h_apr=opt_finite_float(spos.get("funding_apr_pct")),
            cum_funding_usd=round(primary_funding_usd + hedge_funding_usd, 4),
            cum_fees_usd=rt_cost_usd,
            net_pnl_usd=final_rt_net_pnl,
            qualifier="settlement_00",
        )
        settlement_positions.pop(coin, None)
        if cfg.losing_coin_cooldown_hours > 0.0 and final_rt_net_pnl < 0.0:
            coin_loss_cooldowns[coin] = ts_ms + int(cfg.losing_coin_cooldown_hours * 3_600_000)
        trade_rows.append(
            {
                "ts_ms": ts_ms,
                "sleeve": "settlement_00",
                "action": "SETTLEMENT_CLOSE",
                "coin": coin,
                "side": side,
                "notional_usd": notional,
                "price": exit_px,
                "cost_usd": round(exit_fee, 4),
                "round_trip_cost_usd": rt_cost_usd,
                "funding_pnl_usd": round(funding_usd, 4),
                "settlement_capture_usd": settlement_capture_usd,
                "primary_funding_usd": round(primary_funding_usd, 4),
                "hedge_funding_usd": round(hedge_funding_usd, 4),
                "basis_pnl_usd": round(price_pnl + hedge_pnl, 4),
                "price_pnl_usd": round(price_pnl, 4),
                "hedge_pnl_usd": round(hedge_pnl, 4),
                "net_pnl_usd": close_net_pnl,
                "final_net_pnl_usd": final_rt_net_pnl,
                "hours_held": round(max(0.0, elapsed_min) / 60.0, 4),
                "hold_minutes": round(max(0.0, elapsed_min), 2),
                "crossed_settlement": bool(crossed_settlement),
                "target_event_ts": target_ev_str,
                "opened_lag_sec": opened_lag,
                "beta_hedged": is_hedged,
                "hedge_coin": h_coin,
                "hedge_notional_usd": round(h_ntl, 2),
                "beta_value": round(beta_val, 4),
                "avg_unhedged_beta_usd": avg_unhedged_beta_usd,
                "vol_scale": round(as_float(spos.get("vol_scale"), 1.0), 4),
                "residual_vol_18m_bps": opt_finite_float(spos.get("residual_vol_18m_bps")),
                "snr": opt_finite_float(spos.get("snr")),
                "execution_mode": str(spos.get("execution_mode") or ("maker_alo" if cfg.settlement_use_maker_alo else "taker")),
                "reason": stop_loss_detail if stop_loss_triggered else ("settlement_max_hold_timeout" if timed_out else "realized_settlement_exit"),
            }
        )

    dt_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    sec_in_hour = dt_utc.minute * 60 + dt_utc.second
    win_start_sec = max(0, min(3599, int(cfg.settlement_entry_window_start_sec)))
    win_end_sec = max(win_start_sec, min(3599, int(cfg.settlement_entry_window_end_sec)))
    entry_window_ok = (not cfg.enforce_settlement_entry_window) or (win_start_sec <= sec_in_hour <= win_end_sec)
    snap_age_ms = (ts_ms - snap_obs_ms) if (snap_obs_ms > 0 and ts_ms >= snap_obs_ms) else float("inf")
    funding_obs_fresh = (
        cfg.max_funding_age_minutes <= 0.0
        or (snap_obs_ms > 0 and snap_age_ms <= cfg.max_funding_age_minutes * 60_000.0)
        or has_live_funding
    )
    snapshot_obs_fresh = (
        cfg.max_snapshot_age_hours <= 0.0
        or (snap_obs_ms > 0 and snap_age_ms <= cfg.max_snapshot_age_hours * 3_600_000.0)
    )
    study_obs_fresh = snapshot_obs_fresh or has_live_micro_rows
    if cfg.enforce_settlement_entry_window:
        can_open_settlement = (
            study_obs_fresh
            and funding_obs_fresh
            and (fresh_snapshot or has_live_marks or has_live_funding or has_live_micro_rows)
        )
    else:
        can_open_settlement = (fresh_snapshot or has_live_micro_rows) and (prev_snap_obs_ms == 0 or study_obs_fresh)
    is_idle_post_settlement_noop = (
        dt_utc.minute < 30
        and (not cfg.h2_bounce_enabled)
        and (not has_open)
        and (not settlement_positions)
        and (not positions)
        and settlement_trades == 0
    )
    if (
        not exit_only
        and not entry_window_ok
        and funding_micro
        and cfg.enforce_settlement_entry_window
        and not is_idle_post_settlement_noop
    ):
        record_gate_rejection(
            state,
            ts_ms=ts_ms,
            symbol="ALL",
            venue="hyperliquid",
            apr_pct=0.0,
            reason="post_settlement_window" if dt_utc.minute < 30 else "outside_entry_window",
            detail=f"utc={dt_utc.strftime('%H:%M:%S')} outside :{win_start_sec // 60:02d}:{win_start_sec % 60:02d}..:{win_end_sec // 60:02d}:{win_end_sec % 60:02d}",
        )
    if not exit_only and entry_window_ok and can_open_settlement:
        settle_hour_ms = (
            ((ts_ms // 3_600_000) + 1) * 3_600_000
            if (cfg.enforce_settlement_entry_window or sec_in_hour >= win_start_sec)
            else (ts_ms // 3_600_000) * 3_600_000
        )
        liquid_1m_coins = {str(c).strip().upper() for c in cfg.settlement_liquid_1m_coins}
        blocked_coins = {str(c).strip().upper() for c in cfg.settlement_blocked_coins if str(c).strip()}
        live_betas_u = {
            str(k).strip().upper(): float(v)
            for k, v in (live_betas or {}).items()
            if opt_finite_float(v) is not None
        }
        live_rvol_u = {
            str(k).strip().upper(): float(v)
            for k, v in (live_residual_vol_18m_bps or {}).items()
            if opt_finite_float(v) is not None and float(v) > 0.0
        }
        qual_micro: list[tuple[float, int, dict[str, Any], float, str, float, float | None, float | None, float, float | None, float, bool, float | None]] = []
        for r in funding_micro:
            coin = str(r.get("coin") or "").strip().upper()
            if not coin or coin in blocked_coins:
                if coin in blocked_coins:
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=coin,
                        venue="hyperliquid",
                        apr_pct=abs(as_float(r.get("funding_hourly_bps")) * 87.6),
                        reason="blocked_coin",
                        detail="coin in settlement_blocked_coins",
                    )
                continue
            if cfg.losing_coin_cooldown_hours > 0.0 and ts_ms < coin_loss_cooldowns.get(coin, 0):
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=coin,
                    venue="hyperliquid",
                    apr_pct=abs(as_float(r.get("funding_hourly_bps")) * 87.6),
                    reason="coin_loss_cooldown",
                    detail=f"until={coin_loss_cooldowns[coin]}",
                )
                continue
            if not snapshot_obs_fresh and coin not in live_micro_coins:
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=coin,
                    venue="hyperliquid",
                    apr_pct=abs(as_float(r.get("funding_hourly_bps")) * 87.6),
                    reason="stale_snapshot",
                    detail="snapshot expired and coin not refreshed by live scan",
                )
                continue
            eff_mark_px = as_float(mark_by_coin.get(coin), as_float(r.get("mark_px")))
            eff_oi_usd = live_oi_map.get(coin, as_float(r.get("open_interest_usd")))
            tier2_enabled = 0.0 < cfg.settlement_tier2_min_oi_usd < cfg.settlement_min_oi_usd
            eff_min_oi = cfg.settlement_tier2_min_oi_usd if tier2_enabled else cfg.settlement_min_oi_usd
            if cfg.enable_oi_scaled_clip_gate and cfg.settlement_oi_scaled_min_oi_usd > 0.0:
                eff_min_oi = min(eff_min_oi, float(cfg.settlement_oi_scaled_min_oi_usd))
            if eff_oi_usd < eff_min_oi or eff_mark_px <= 0.0:
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=coin,
                    venue="hyperliquid",
                    apr_pct=abs(as_float(r.get("funding_hourly_bps")) * 87.6),
                    reason="min_oi",
                    detail=f"oi={eff_oi_usd:.0f} < {eff_min_oi:.0f}",
                )
                continue
            is_tier2_oi = tier2_enabled and eff_oi_usd < cfg.settlement_min_oi_usd
            tier_slot_scale = (
                max(0.10, min(1.0, float(cfg.settlement_tier2_slot_scale)))
                if is_tier2_oi
                else 1.0
            )
            raw_l2_book = (
                live_l2_books_u.get(coin)
                or r.get("l2_book")
                or ((r.get("bids"), r.get("asks")) if ("bids" in r and "asks" in r) else None)
            )
            l2_levels = _extract_l2_levels(raw_l2_book)
            l2_slip_gate_active = (
                cfg.enable_oi_scaled_clip_gate and cfg.settlement_oi_scaled_max_slippage_bps > 0.0
            ) or (l2_levels is not None and cfg.settlement_oi_scaled_max_slippage_bps > 0.0)
            if l2_slip_gate_active and not eff_adaptive_l2_enabled:
                if l2_levels is not None:
                    pre_fund_bps = as_float(live_funding_map.get(coin), as_float(r.get("funding_hourly_bps")))
                    pre_side = str(r.get("receiver_side") or ("short" if pre_fund_bps >= 0.0 else "long"))
                    pre_clip = round(cfg.settlement_slot_notional_usd * tier_slot_scale, 2)
                    if cfg.enable_oi_scaled_clip_gate and cfg.settlement_max_clip_oi_share > 0.0 and eff_oi_usd > 0.0:
                        pre_clip = min(pre_clip, round(eff_oi_usd * float(cfg.settlement_max_clip_oi_share), 2))
                    oi_scaled_bbo = _compute_l2_book_slip_bps(l2_levels, side=pre_side, clip_usd=pre_clip)
                    if (
                        oi_scaled_bbo is None
                        or (not math.isfinite(oi_scaled_bbo))
                        or oi_scaled_bbo > float(cfg.settlement_oi_scaled_max_slippage_bps)
                    ):
                        slip_det = f"{oi_scaled_bbo:.2f}bps" if oi_scaled_bbo is not None else "insufficient_depth"
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=coin,
                            venue="hyperliquid",
                            apr_pct=abs(as_float(r.get("funding_hourly_bps")) * 87.6),
                            reason="l2_slippage",
                            detail=f"oi={eff_oi_usd:.0f} l2_slip={slip_det}>{cfg.settlement_oi_scaled_max_slippage_bps:.1f}bps",
                        )
                        continue
                else:
                    oi_scaled_bbo = live_bbo_map.get(coin)
                    if oi_scaled_bbo is None:
                        oi_scaled_bbo = opt_finite_float(r.get("l2_slip_bps"))
                    if oi_scaled_bbo is None:
                        oi_scaled_bbo = opt_finite_float(r.get("bbo_spread_bps"))
                    if (
                        oi_scaled_bbo is not None
                        and math.isfinite(oi_scaled_bbo)
                        and oi_scaled_bbo > float(cfg.settlement_oi_scaled_max_slippage_bps)
                    ):
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=coin,
                            venue="hyperliquid",
                            apr_pct=abs(as_float(r.get("funding_hourly_bps")) * 87.6),
                            reason="l2_slippage",
                            detail=f"oi={eff_oi_usd:.0f} bbo_slip={oi_scaled_bbo:.2f}bps>{cfg.settlement_oi_scaled_max_slippage_bps:.1f}bps",
                        )
                        continue
            if (not cfg.enable_economic_spread_gate) and is_tier2_oi and cfg.settlement_tier2_max_spread_bps > 0.0:
                coin_bbo_sp = live_bbo_map.get(coin)
                if coin_bbo_sp is not None and coin_bbo_sp > cfg.settlement_tier2_max_spread_bps:
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=coin,
                        venue="hyperliquid",
                        apr_pct=abs(as_float(r.get("funding_hourly_bps")) * 87.6),
                        reason="tier2_wide_spread",
                        detail=f"oi={eff_oi_usd:.0f} bbo_spread={coin_bbo_sp:.2f}bps>{cfg.settlement_tier2_max_spread_bps:.1f}bps",
                    )
                    continue
            snap_fund_bps = as_float(r.get("funding_hourly_bps"))
            snap_side = str(r.get("receiver_side") or ("short" if snap_fund_bps >= 0.0 else "long"))
            if coin in live_funding_map:
                eff_fund_bps = live_funding_map[coin]
                if abs(eff_fund_bps) < 1e-6:
                    continue
                eff_side = "short" if eff_fund_bps > 0.0 else "long"
                if eff_side != snap_side:
                    # Live funding flipped sign since empirical snapshot -> do not enter stale direction!
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=coin,
                        venue="hyperliquid",
                        apr_pct=abs(eff_fund_bps * 87.6),
                        reason="funding_sign_flip",
                        detail=f"live={eff_side} != snap={snap_side}",
                    )
                    continue
                live_fund_delta_bps = abs(eff_fund_bps) - abs(snap_fund_bps)
            else:
                eff_fund_bps = snap_fund_bps
                eff_side = snap_side
                live_fund_delta_bps = 0.0
            eff_fund_apr_pct = eff_fund_bps * 87.6
            if cfg.settlement_short_positive_funding_only and not cfg.allow_long_negative_funding and eff_fund_apr_pct <= 0.0:
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=coin,
                    venue="hyperliquid",
                    apr_pct=eff_fund_apr_pct,
                    reason="neg_funding_blocked",
                    detail=f"apr={eff_fund_apr_pct:+.1f}%<=0 (short_positive_funding_only)",
                )
                continue
            if eff_fund_apr_pct > 0.0 and cfg.settlement_min_pos_apr_pct > 0.0:
                eff_min_apr_req = (
                    min(cfg.settlement_min_abs_apr_pct, cfg.settlement_min_pos_apr_pct)
                    if cfg.settlement_min_abs_apr_pct > 0.0
                    else cfg.settlement_min_pos_apr_pct
                )
            else:
                eff_min_apr_req = cfg.settlement_min_abs_apr_pct
            if eff_min_apr_req > 0.0 and abs(eff_fund_apr_pct) < eff_min_apr_req:
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=coin,
                    venue="hyperliquid",
                    apr_pct=abs(eff_fund_apr_pct),
                    reason="min_apr",
                    detail=f"|apr|={abs(eff_fund_apr_pct):.1f}% < {eff_min_apr_req:.1f}%",
                )
                continue
            eff_rt_cost_bps = cfg.effective_settlement_rt_cost_bps
            coin_bbo_sp = live_bbo_map.get(coin)
            coin_bbo_src = live_bbo_source_map.get(coin)
            if l2_levels is not None:
                bb_l1, ba_l1 = l2_levels[0][0][0], l2_levels[1][0][0]
                mid_l1 = 0.5 * (bb_l1 + ba_l1)
                if mid_l1 > 0.0 and ba_l1 >= bb_l1:
                    l1_from_book = round(((ba_l1 - bb_l1) / mid_l1) * 1e4, 4)
                    if coin_bbo_sp is None or coin_bbo_src == "impact_fallback":
                        coin_bbo_sp = l1_from_book
                        coin_bbo_src = "l2_book"
            if cfg.enable_economic_spread_gate:
                if coin_bbo_sp is None or not math.isfinite(coin_bbo_sp) or coin_bbo_sp < 0.0:
                    if cfg.fail_closed_missing_bbo_spread:
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=coin,
                            venue="hyperliquid",
                            apr_pct=abs(eff_fund_apr_pct),
                            reason="missing_bbo_spread",
                            detail=f"oi={eff_oi_usd:.0f} missing_live_bbo_spread",
                        )
                        continue
                else:
                    eff_ev_spread_bps = float(coin_bbo_sp)
                    eff_cap_spread_bps = float(coin_bbo_sp)
                    if cfg.settlement_use_maker_alo:
                        if coin_bbo_src in ("market_data_bus", "l2_book") or (
                            coin_bbo_src is None and l2_levels is not None
                        ):
                            queue_frac = max(0.0, min(1.0, float(cfg.settlement_maker_l1_queue_slip_fraction)))
                            maker_sp = queue_frac * float(coin_bbo_sp)
                            if l2_levels is not None:
                                est_clip = round(cfg.settlement_slot_notional_usd * tier_slot_scale, 2)
                                if (
                                    cfg.enable_oi_scaled_clip_gate
                                    and cfg.settlement_max_clip_oi_share > 0.0
                                    and eff_oi_usd > 0.0
                                ):
                                    est_clip = min(
                                        est_clip,
                                        round(eff_oi_usd * float(cfg.settlement_max_clip_oi_share), 2),
                                    )
                                clip_l2_slip = _compute_l2_book_slip_bps(l2_levels, side=eff_side, clip_usd=est_clip)
                                if clip_l2_slip is not None and math.isfinite(clip_l2_slip):
                                    maker_sp = min(float(coin_bbo_sp), maker_sp + 0.25 * float(clip_l2_slip))
                            eff_ev_spread_bps = round(max(0.0, maker_sp), 4)
                            eff_cap_spread_bps = float(coin_bbo_sp)
                        elif coin_bbo_src == "impact_fallback":
                            fb_scale = max(0.05, min(1.0, float(cfg.settlement_maker_impact_fallback_scale)))
                            eff_ev_spread_bps = round(min(float(coin_bbo_sp), max(0.5, float(coin_bbo_sp) * fb_scale)), 4)
                            eff_cap_spread_bps = eff_ev_spread_bps
                    raw_impact_hard_cap = (
                        max(50.0, 2.5 * float(cfg.settlement_max_spread_bps))
                        if (coin_bbo_src == "impact_fallback" and cfg.settlement_max_spread_bps > 0.0)
                        else 0.0
                    )
                    if cfg.settlement_max_spread_bps > 0.0 and (
                        eff_cap_spread_bps > cfg.settlement_max_spread_bps
                        or (raw_impact_hard_cap > 0.0 and float(coin_bbo_sp) > raw_impact_hard_cap)
                    ):
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=coin,
                            venue="hyperliquid",
                            apr_pct=abs(eff_fund_apr_pct),
                            reason="wide_spread_hard_cap",
                            detail=f"bbo_spread={eff_cap_spread_bps:.2f}bps>{cfg.settlement_max_spread_bps:.1f}bps",
                        )
                        continue
                    req_ev_fund_bps = float(cfg.settlement_spread_ev_mult) * (eff_ev_spread_bps + eff_rt_cost_bps)
                    if cfg.settlement_spread_ev_mult > 0.0 and abs(eff_fund_bps) < req_ev_fund_bps:
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=coin,
                            venue="hyperliquid",
                            apr_pct=abs(eff_fund_apr_pct),
                            reason="spread_ev_insufficient",
                            detail=f"|fund|={abs(eff_fund_bps):.2f}bps<{cfg.settlement_spread_ev_mult:.1f}x({eff_ev_spread_bps:.2f}+{eff_rt_cost_bps:.2f})",
                        )
                        continue
                    if (
                        cfg.settlement_wide_spread_scale_bps > 0.0
                        and eff_cap_spread_bps > cfg.settlement_wide_spread_scale_bps
                    ):
                        tier_slot_scale *= max(0.10, min(1.0, float(cfg.settlement_wide_spread_slot_scale)))
            row_rt_bps = as_float(r.get("round_trip_maker_bps"), 2.0 * float(cfg.maker_fee_bps))
            rt_cost_adj_bps = (
                (row_rt_bps - eff_rt_cost_bps)
                if (cfg.settlement_use_maker_alo and cfg.settlement_alo_rt_cost_bps > 0.0)
                else 0.0
            )
            cap_1m = as_float(r.get("net_capture_1m_bps")) + live_fund_delta_bps + rt_cost_adj_bps
            cap_5m = as_float(r.get("net_capture_5m_bps")) + live_fund_delta_bps + rt_cost_adj_bps
            hedge_fund_drag_bps = 0.0
            if cfg.settlement_beta_hedge:
                cand_h_chk = (
                    str(r.get("hedge_coin") or "").strip().upper()
                    or ("ETH" if coin == "BTC" else cfg.settlement_hedge_coin.strip().upper())
                )
                h_px_chk = as_float(mark_by_coin.get(cand_h_chk))
                raw_beta_chk = (
                    opt_finite_float(live_betas_u.get(coin))
                    if coin in live_betas_u
                    else opt_finite_float(r.get("beta_btc"))
                )
                if raw_beta_chk is None:
                    raw_beta_chk = as_float(cfg.settlement_default_beta, 1.0)
                if h_px_chk <= 0.0 or raw_beta_chk <= 0.0:
                    # Fail-closed: never open an unhedged directional settlement trade when beta hedge is required
                    record_gate_rejection(
                        state,
                        ts_ms=ts_ms,
                        symbol=coin,
                        venue="hyperliquid",
                        apr_pct=abs(eff_fund_apr_pct),
                        reason="missing_beta_hedge",
                        detail=f"hedge={cand_h_chk} px={h_px_chk:.4f} beta={raw_beta_chk:.4f}",
                    )
                    continue
                beta_chk = max(0.5, min(2.5, raw_beta_chk))
                h_fund_chk = as_float(entry_funding_bps_by_coin.get(cand_h_chk), 0.0)
                side_sgn_chk = -1.0 if eff_side == "short" else 1.0
                hedge_sgn_chk = -side_sgn_chk
                # Signed hedge funding contribution + round-trip beta-hedge execution fee per 1x primary notional in bps
                eff_fee_bps_chk = eff_settlement_maker_one_way_bps if cfg.settlement_use_maker_alo else cfg.taker_fee_bps
                hedge_rt_fee_bps = 2.0 * beta_chk * eff_fee_bps_chk
                hedge_fund_contrib_bps = (-hedge_sgn_chk) * beta_chk * h_fund_chk
                hedge_fund_drag_bps = hedge_fund_contrib_bps - hedge_rt_fee_bps
            primary_ow_fee_chk = eff_settlement_maker_one_way_bps if cfg.settlement_use_maker_alo else cfg.taker_fee_bps
            primary_rt_fee_chk = 2.0 * primary_ow_fee_chk
            total_rt_fee_chk = primary_rt_fee_chk + (hedge_rt_fee_bps if cfg.settlement_beta_hedge else 0.0)
            min_fund_hurdle_bps = total_rt_fee_chk + max(0.0, float(cfg.settlement_min_net_funding_bps))
            if (cfg.settlement_alo_rt_cost_bps > 0.0 or cfg.settlement_min_net_funding_bps > 0.0) and abs(eff_fund_bps) < min_fund_hurdle_bps:
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=coin,
                    venue="hyperliquid",
                    apr_pct=abs(eff_fund_apr_pct),
                    reason="min_funding_net_cost",
                    detail=f"|fund|={abs(eff_fund_bps):.2f}bps < hurdle={min_fund_hurdle_bps:.2f}bps (rt={total_rt_fee_chk:.2f}bps)",
                )
                continue
            primary_extra_fee_bps = (
                0.0
                if cfg.settlement_use_maker_alo
                else max(0.0, 2.0 * (cfg.taker_fee_bps - eff_settlement_maker_one_way_bps))
            )
            eff_cap_1m = cap_1m - primary_extra_fee_bps + hedge_fund_drag_bps
            eff_cap_5m = cap_5m - primary_extra_fee_bps + hedge_fund_drag_bps
            if eff_cap_1m < cfg.settlement_min_capture_1m_bps:
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=coin,
                    venue="hyperliquid",
                    apr_pct=abs(eff_fund_apr_pct),
                    reason="min_capture",
                    detail=f"cap_1m={eff_cap_1m:.2f} < {cfg.settlement_min_capture_1m_bps:.2f}",
                )
                continue
            can_enforce_1m = 0 < cfg.min_tick_interval_ms <= 60_000
            if can_enforce_1m and coin in liquid_1m_coins and eff_cap_1m >= cfg.settlement_min_capture_5m_bps:
                selected_cap, exit_horizon_min = eff_cap_1m, 1
            else:
                selected_cap, exit_horizon_min = eff_cap_5m, 5
            if selected_cap >= cfg.settlement_min_capture_5m_bps:
                rvol_18m = live_rvol_u.get(coin)
                if rvol_18m is None:
                    snap_rvol = opt_finite_float(r.get("residual_vol_18m_bps"))
                    rvol_18m = snap_rvol if (snap_rvol is not None and snap_rvol > 0.0) else None
                snr_val = round(selected_cap / rvol_18m, 4) if (rvol_18m is not None and rvol_18m > 0.0) else None
                eff_min_snr = (
                    max(float(cfg.settlement_min_snr), float(cfg.settlement_tier2_min_snr))
                    if is_tier2_oi
                    else float(cfg.settlement_min_snr)
                )
                if eff_min_snr > 0.0:
                    if rvol_18m is None or rvol_18m <= 0.0:
                        if cfg.settlement_fail_closed_missing_residual_vol:
                            record_gate_rejection(
                                state,
                                ts_ms=ts_ms,
                                symbol=coin,
                                venue="hyperliquid",
                                apr_pct=abs(eff_fund_apr_pct),
                                reason="missing_residual_vol",
                                detail=f"cap={selected_cap:.2f}bps missing_rvol18m",
                            )
                            continue
                    elif snr_val is not None and snr_val < eff_min_snr:
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=coin,
                            venue="hyperliquid",
                            apr_pct=abs(eff_fund_apr_pct),
                            reason="low_snr",
                            detail=f"snr={snr_val:.3f} (cap={selected_cap:.2f}bps/rvol18m={rvol_18m:.1f}bps) < {eff_min_snr:.2f}",
                        )
                        continue
                adaptive_clip_override: float | None = None
                adaptive_clip_scale = 1.0
                adaptive_l2_resized = False
                entry_l2_slip_bps: float | None = None
                if l2_slip_gate_active and eff_adaptive_l2_enabled:
                    cand_vol_scale = compute_settlement_residual_vol_scale(rvol_18m, cfg)
                    full_clip_usd = round(cfg.settlement_slot_notional_usd * cand_vol_scale * tier_slot_scale, 2)
                    if cfg.enable_oi_scaled_clip_gate and cfg.settlement_max_clip_oi_share > 0.0 and eff_oi_usd > 0.0:
                        full_clip_usd = min(full_clip_usd, round(eff_oi_usd * float(cfg.settlement_max_clip_oi_share), 2))
                    max_slip_cap = float(cfg.settlement_oi_scaled_max_slippage_bps)
                    scalar_slip = live_bbo_map.get(coin)
                    if scalar_slip is None:
                        scalar_slip = opt_finite_float(r.get("l2_slip_bps"))
                    if scalar_slip is None:
                        scalar_slip = opt_finite_float(r.get("bbo_spread_bps"))
                    tob_floor_bps = (
                        0.5 * float(opt_finite_float(r.get("bbo_spread_bps")) or 0.0)
                        if (opt_finite_float(r.get("l2_slip_bps")) is not None and opt_finite_float(r.get("bbo_spread_bps")) is not None)
                        else 0.0
                    )
                    full_slip = (
                        _compute_l2_book_slip_bps(l2_levels, side=eff_side, clip_usd=full_clip_usd)
                        if l2_levels is not None
                        else scalar_slip
                    )
                    full_failed_slip = (l2_levels is not None and full_slip is None) or (
                        full_slip is not None and math.isfinite(full_slip) and full_slip > max_slip_cap
                    )
                    if full_failed_slip:
                        ev_slip_cap = (
                            max_slip_cap
                            if cfg.settlement_use_maker_alo
                            else min(max_slip_cap, max(0.0, selected_cap - 1e-3))
                        )
                        net_ev_after_fees_ok = selected_cap > 0.0 and abs(eff_fund_bps) > total_rt_fee_chk
                        best_clip, best_slip, best_scale = (
                            _find_adaptive_l2_clip(
                                full_clip_usd=full_clip_usd,
                                max_slip_bps=ev_slip_cap,
                                min_scale=eff_min_adaptive_scale,
                                min_clip_usd=eff_min_adaptive_usd,
                                l2_levels=l2_levels,
                                side=eff_side,
                                full_scalar_slip_bps=scalar_slip,
                                tob_floor_bps=tob_floor_bps,
                            )
                            if (net_ev_after_fees_ok and ev_slip_cap > 0.0)
                            else (None, full_slip, 0.0)
                        )
                        if best_clip is None or best_slip is None or not net_ev_after_fees_ok:
                            slip_det = f"{full_slip:.2f}bps" if full_slip is not None else "insufficient_depth"
                            min_det = f"{best_slip:.2f}bps" if best_slip is not None else "insufficient_depth"
                            record_gate_rejection(
                                state,
                                ts_ms=ts_ms,
                                symbol=coin,
                                venue="hyperliquid",
                                apr_pct=abs(eff_fund_apr_pct),
                                reason="l2_slippage",
                                detail=f"oi={eff_oi_usd:.0f} full_slip={slip_det} min_clip_slip={min_det}>{max_slip_cap:.1f}bps",
                            )
                            continue
                        adaptive_clip_override = best_clip
                        adaptive_clip_scale = best_scale
                        adaptive_l2_resized = True
                        entry_l2_slip_bps = best_slip
                    else:
                        entry_l2_slip_bps = full_slip
                qual_micro.append(
                    (
                        selected_cap,
                        exit_horizon_min,
                        r,
                        eff_fund_bps,
                        eff_side,
                        eff_fund_apr_pct,
                        rvol_18m,
                        snr_val,
                        tier_slot_scale,
                        adaptive_clip_override,
                        adaptive_clip_scale,
                        adaptive_l2_resized,
                        entry_l2_slip_bps,
                    )
                )
            else:
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=coin,
                    venue="hyperliquid",
                    apr_pct=abs(eff_fund_apr_pct),
                    reason="min_capture",
                    detail=f"cap={selected_cap:.2f} < {cfg.settlement_min_capture_5m_bps:.2f}",
                )
        qual_micro.sort(
            key=lambda item: (
                -(item[7] if (cfg.settlement_min_snr > 0.0 and item[7] is not None) else item[0]),
                -item[0],
            )
        )
        target_ev_open_str = datetime.fromtimestamp(settle_hour_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        opened_lag_open = round((ts_ms - settle_hour_ms) / 1000.0, 1)
        eff_min_free_cash_share = max(0.0, min(0.95, as_float(cfg.min_free_cash_share, 0.05)))
        for (
            selected_cap,
            exit_horizon_min,
            r,
            eff_fund_bps,
            side,
            eff_fund_apr_pct,
            rvol_18m,
            snr_val,
            tier_slot_scale,
            adaptive_clip_override,
            adaptive_clip_scale,
            adaptive_l2_resized,
            entry_l2_slip_bps,
        ) in qual_micro:
            if len(settlement_positions) + len(positions) >= cfg.max_slots:
                break
            if cfg.enforce_settlement_entry_window and ts_ms >= settle_hour_ms:
                # Fail-closed invariant: never open a :00 settlement position at or after :00:00 UTC!
                break
            coin = str(r.get("coin") or "").strip().upper()
            if not coin or coin in blocked_coins or coin in settlement_positions:
                continue
            dedup_key = f"{coin}:{settle_hour_ms}"
            if dedup_key in seen_settlement_set:
                continue
            entry_px = as_float(mark_by_coin.get(coin), as_float(r.get("mark_px")))
            vol_scale = compute_settlement_residual_vol_scale(rvol_18m, cfg)
            if adaptive_clip_override is not None:
                notional = adaptive_clip_override
            else:
                notional = round(cfg.settlement_slot_notional_usd * vol_scale * tier_slot_scale, 2)
                if cfg.enable_oi_scaled_clip_gate and cfg.settlement_max_clip_oi_share > 0.0:
                    eff_oi_open = live_oi_map.get(coin, as_float(r.get("open_interest_usd")))
                    if eff_oi_open > 0.0:
                        notional = min(notional, round(eff_oi_open * float(cfg.settlement_max_clip_oi_share), 2))
            use_maker = bool(cfg.settlement_use_maker_alo)
            entry_fee_bps = eff_settlement_maker_one_way_bps if use_maker else cfg.taker_fee_bps
            entry_fee = notional * entry_fee_bps * 1e-4
            beta_hedged = False
            hedge_coin = ""
            hedge_entry_px = 0.0
            hedge_notional = 0.0
            hedge_fund_bps_open = 0.0
            beta_val_open = as_float(cfg.settlement_default_beta, 1.0)
            if beta_val_open <= 0.0:
                beta_val_open = 1.0
            if cfg.settlement_beta_hedge:
                cand_h = (
                    str(r.get("hedge_coin") or "").strip().upper()
                    or ("ETH" if coin == "BTC" else cfg.settlement_hedge_coin.strip().upper())
                )
                h_px = as_float(mark_by_coin.get(cand_h))
                raw_beta = (
                    opt_finite_float(live_betas_u.get(coin))
                    if coin in live_betas_u
                    else opt_finite_float(r.get("beta_btc"))
                )
                if raw_beta is None:
                    raw_beta = as_float(cfg.settlement_default_beta, 1.0)
                if h_px <= 0.0 or raw_beta <= 0.0:
                    continue
                beta_val_open = max(0.5, min(2.5, raw_beta))
                beta_hedged = True
                hedge_coin = cand_h
                hedge_entry_px = h_px
                hedge_notional = round(notional * beta_val_open, 2)
                hedge_fund_bps_open = as_float(entry_funding_bps_by_coin.get(cand_h), 0.0)
                entry_fee += hedge_notional * entry_fee_bps * 1e-4
            side_sign_open = -1.0 if side == "short" else 1.0
            unhedged_beta_open = (
                round(abs(side_sign_open * notional * beta_val_open + (-side_sign_open) * hedge_notional), 4)
                if beta_hedged
                else round(abs(notional * beta_val_open), 4)
            )
            margin_ratio = max(0.05, min(1.0, as_float(cfg.settlement_margin_ratio, 0.25)))
            pos_margin_locked = round((notional + (hedge_notional if beta_hedged else 0.0)) * margin_ratio, 2)
            cur_eq_settle = (
                prev_equity_start
                + tick_funding_usd
                + tick_settlement_price_pnl_usd
                + tick_bounce_pnl_usd
                + tick_reserve_yield_usd
                - tick_costs_usd
            )
            locked_settle = _compute_locked_margin_usd(positions, settlement_positions, cfg)
            free_cash_settle = cur_eq_settle - locked_settle
            min_free_cash_settle = max(0.0, cur_eq_settle) * eff_min_free_cash_share
            if pos_margin_locked <= 0.0 or (free_cash_settle - pos_margin_locked - entry_fee) < min_free_cash_settle:
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=coin,
                    venue="hyperliquid",
                    apr_pct=abs(eff_fund_apr_pct),
                    reason="margin_cap",
                    detail=(
                        f"free_cash={free_cash_settle:.2f}-req={pos_margin_locked + entry_fee:.2f}"
                        f"<min={min_free_cash_settle:.2f}"
                    ),
                )
                continue
            exec_mode = "maker_alo" if use_maker else "taker"
            tick_costs_usd += entry_fee
            settlement_opened += 1
            settlement_positions[coin] = {
                "coin": coin,
                "side": side,
                "notional_usd": notional,
                "margin_locked_usd": pos_margin_locked,
                "entry_mark_px": entry_px,
                "funding_hourly_bps": eff_fund_bps,
                "entry_funding_apr_pct": round(eff_fund_apr_pct, 2),
                "entry_fee_usd": round(entry_fee, 4),
                "opened_ms": ts_ms,
                "opened_snap_ms": snap_obs_ms,
                "settlement_hour_ms": settle_hour_ms,
                "target_event_ts": target_ev_open_str,
                "opened_lag_sec": opened_lag_open,
                "exit_horizon_min": exit_horizon_min,
                "entry_lead_sec": cfg.settlement_entry_lead_sec,
                "beta_hedged": beta_hedged,
                "beta_value": round(beta_val_open, 4),
                "unhedged_beta_usd": unhedged_beta_open,
                "hedge_coin": hedge_coin,
                "hedge_entry_px": hedge_entry_px,
                "hedge_notional_usd": hedge_notional,
                "hedge_funding_hourly_bps": hedge_fund_bps_open,
                "vol_scale": vol_scale,
                "adaptive_clip_scale": adaptive_clip_scale,
                "adaptive_l2_resized": adaptive_l2_resized,
                "entry_l2_slip_bps": round(entry_l2_slip_bps, 4) if entry_l2_slip_bps is not None else None,
                "bbo_spread_bps": round(live_bbo_map[coin], 4) if coin in live_bbo_map else None,
                "bbo_source": live_bbo_source_map.get(coin),
                "impact_spread_bps": round(live_impact_map[coin], 4) if coin in live_impact_map else None,
                "residual_vol_18m_bps": round(rvol_18m, 2) if rvol_18m is not None else None,
                "snr": snr_val,
                "execution_mode": exec_mode,
            }
            seen_settlements.append(dedup_key)
            seen_settlement_set.add(dedup_key)
            trade_rows.append(
                {
                    "ts_ms": ts_ms,
                    "sleeve": "settlement_00",
                    "action": "SETTLEMENT_OPEN",
                    "coin": coin,
                    "side": side,
                    "notional_usd": notional,
                    "price": entry_px,
                    "cost_usd": round(entry_fee, 4),
                    "net_pnl_usd": round(-entry_fee, 4),
                    "spread_apr_pct": round(abs(eff_fund_apr_pct), 2),
                    "target_event_ts": target_ev_open_str,
                    "settle_hour_ms": settle_hour_ms,
                    "opened_lag_sec": opened_lag_open,
                    "beta_hedged": beta_hedged,
                    "beta_value": round(beta_val_open, 4),
                    "hedge_coin": hedge_coin,
                    "hedge_notional_usd": hedge_notional,
                    "avg_unhedged_beta_usd": unhedged_beta_open,
                    "vol_scale": vol_scale,
                    "adaptive_clip_scale": adaptive_clip_scale,
                    "adaptive_l2_resized": adaptive_l2_resized,
                    "entry_l2_slip_bps": round(entry_l2_slip_bps, 4) if entry_l2_slip_bps is not None else None,
                    "residual_vol_18m_bps": round(rvol_18m, 2) if rvol_18m is not None else None,
                    "snr": snr_val,
                    "execution_mode": exec_mode,
                    "exit_horizon_min": exit_horizon_min,
                    "entry_lead_sec": cfg.settlement_entry_lead_sec,
                    "reason": f"signal_oi>=$10M_hist{exit_horizon_min}m({selected_cap:.2f}bps)",
                }
            )

    # 3. Bounded NAV Sanity Guard
    prev_equity = as_float(state.get("equity_usd"), cfg.starting_capital_usd)
    raw_tick_pnl = tick_funding_usd + tick_settlement_price_pnl_usd + tick_bounce_pnl_usd + tick_reserve_yield_usd
    raw_ret_pct = (raw_tick_pnl / prev_equity * 100.0) if prev_equity > 0 else 0.0
    pending_ms_f = opt_finite_float(state.get("nav_guard_pending_ms"))
    nav_guard_pending: int | None = int(pending_ms_f) if (pending_ms_f is not None and pending_ms_f > 0.0) else None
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
        settlement_positions = settlement_backup
        coin_loss_cooldowns = coin_loss_cooldowns_backup
        tick_funding_usd = 0.0
        tick_settlement_price_pnl_usd = 0.0
        tick_settlement_capture_usd = 0.0
        tick_hedge_pnl_usd = 0.0
        tick_bounce_pnl_usd = 0.0
        tick_reserve_yield_usd = 0.0
        tick_costs_usd = 0.0
        trade_rows = []
        settlement_trades = 0
        settlement_opened = 0
        closed_unhedged_betas = []
        closed_returns_bps = closed_returns_backup
        state["nav_guard_triggers"] = max(0, _int_safe(state.get("nav_guard_triggers"), 0)) + 1

    # 4. Close H2 bounce positions hitting TP / SL / time-stop (or cancel stale resting ALO)
    if not nav_guard_triggered:
        for coin, pos in list(positions.items()):
            mark_px = mark_by_coin.get(coin)
            hours_held = as_float(pos.get("hours_held"))
            if pos.get("status") == "resting_alo":
                if hours_held >= cfg.h2_max_hold_hours or coin not in cluster_by_coin:
                    positions.pop(coin, None)
                    trade_rows.append(
                        {
                            "ts_ms": ts_ms,
                            "sleeve": "h2_bounce",
                            "action": "CANCEL",
                            "coin": coin,
                            "side": pos.get("side", "long"),
                            "notional_usd": pos.get("notional_usd", 0.0),
                            "price": pos.get("limit_px", 0.0),
                            "cost_usd": 0.0,
                            "net_pnl_usd": 0.0,
                            "reason": "alo_expired_or_wall_gone",
                        }
                    )
                continue

            if mark_px is None or mark_px <= 0.0:
                continue
            side = str(pos.get("side") or "long")
            side_sign = 1.0 if side == "long" else -1.0
            tp_px = as_float(pos.get("tp_px"))
            sl_px = as_float(pos.get("sl_px"))
            c_range = candle_range_by_coin.get(coin)
            eff_low = min(mark_px, c_range[0]) if c_range is not None else mark_px
            eff_high = max(mark_px, c_range[1]) if c_range is not None else mark_px
            hit_tp = (side == "long" and mark_px >= tp_px) or (side == "short" and mark_px <= tp_px)
            hit_sl = (side == "long" and eff_low <= sl_px) or (side == "short" and eff_high >= sl_px)
            hit_time = hours_held >= cfg.h2_max_hold_hours
            if hit_tp or hit_sl or hit_time:
                notional = as_float(pos.get("notional_usd"), cfg.bounce_slot_notional_usd)
                # Conservative priority: stop-loss precedes take-profit on ambiguous intra-interval wicks.
                reason = "stop_loss" if hit_sl else ("take_profit" if hit_tp else "max_hold_exit")
                close_px = sl_px if (hit_sl and sl_px > 0.0 and ((side == "long" and mark_px > sl_px) or (side == "short" and mark_px < sl_px))) else mark_px
                if abs(close_px - mark_px) > 1e-12:
                    qty_c = as_float(pos.get("qty"), notional / mark_px if mark_px > 0 else 0.0)
                    adj_mtm = side_sign * qty_c * (close_px - mark_px)
                    tick_bounce_pnl_usd += adj_mtm
                    pos["cum_pnl_usd"] = round(as_float(pos.get("cum_pnl_usd")) + adj_mtm, 4)
                exit_fee = notional * cfg.maker_fee_bps * 1e-4
                tick_costs_usd += exit_fee
                final_net = as_float(pos.get("cum_pnl_usd")) - as_float(pos.get("cum_cost_usd")) - exit_fee
                bounce_closed += 1
                state["bounce_trades_count"] = max(0, _int_safe(state.get("bounce_trades_count"), 0)) + 1
                if notional > 0.0:
                    closed_returns_bps.append(round((final_net / notional) * 1e4, 4))
                trade_rows.append(
                    {
                        "ts_ms": ts_ms,
                        "sleeve": "h2_bounce",
                        "action": "CLOSE",
                        "coin": coin,
                        "side": side,
                        "notional_usd": notional,
                        "price": close_px,
                        "cost_usd": round(exit_fee, 4),
                        "net_pnl_usd": round(final_net, 4),
                        "reason": reason,
                    }
                )
                finalize_closed_position_timeline(
                    state_dir,
                    strategy_id="micro_alpha_paper",
                    pair=coin,
                    pos=pos,
                    ts_ms=ts_ms,
                    exit_reason=reason,
                    cum_funding_usd=0.0,
                    cum_fees_usd=as_float(pos.get("cum_cost_usd")) + exit_fee,
                    net_pnl_usd=round(final_net, 4),
                    qualifier="h2_bounce",
                )
                positions.pop(coin, None)
                closed_this_tick.add(coin)

    # 5. Place new H2 Liquidation-Wall Bounce passive ALO orders
    if (
        cfg.h2_bounce_enabled
        and not exit_only
        and not nav_guard_triggered
        and (len(settlement_positions) + len(positions)) < cfg.max_slots
    ):
        bounce_cands: list[dict[str, Any]] = []
        for c in clusters:
            setup = detect_h2_bounce_setup(c, cfg)
            if setup is not None and setup["coin"] not in positions and setup["coin"] not in closed_this_tick:
                bounce_cands.append(setup)
        bounce_cands.sort(key=lambda s: -s["wall_usd"])

        bounce_margin_ratio = max(
            0.05,
            min(
                1.0,
                as_float(
                    cfg.bounce_margin_ratio if cfg.bounce_margin_ratio is not None else cfg.settlement_margin_ratio,
                    0.25,
                ),
            ),
        )
        eff_min_free_cash_bounce = max(0.0, min(0.95, as_float(cfg.min_free_cash_share, 0.05)))
        for setup in bounce_cands:
            if (len(settlement_positions) + len(positions)) >= cfg.max_slots:
                break
            coin = setup["coin"]
            req_bounce_margin = round(cfg.bounce_slot_notional_usd * bounce_margin_ratio, 2)
            cur_eq_bounce = (
                prev_equity_start
                + tick_funding_usd
                + tick_settlement_price_pnl_usd
                + tick_bounce_pnl_usd
                + tick_reserve_yield_usd
                - tick_costs_usd
            )
            locked_bounce = _compute_locked_margin_usd(positions, settlement_positions, cfg)
            free_cash_bounce = cur_eq_bounce - locked_bounce
            min_free_cash_bounce = max(0.0, cur_eq_bounce) * eff_min_free_cash_bounce
            if req_bounce_margin <= 0.0 or (free_cash_bounce - req_bounce_margin) < min_free_cash_bounce:
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol=coin,
                    venue="hyperliquid",
                    apr_pct=None,
                    reason="margin_cap",
                    detail=(
                        f"free_cash={free_cash_bounce:.2f}-req={req_bounce_margin:.2f}"
                        f"<min={min_free_cash_bounce:.2f}"
                    ),
                )
                continue
            positions[coin] = {
                "coin": coin,
                "sleeve": "h2_bounce",
                "status": "resting_alo",
                "side": setup["side"],
                "notional_usd": cfg.bounce_slot_notional_usd,
                "margin_locked_usd": req_bounce_margin,
                "wall_usd": setup["wall_usd"],
                "wall_dist_pct": setup["wall_dist_pct"],
                "bounce_offset_pct": setup["bounce_offset_pct"],
                "limit_px": setup["limit_px"],
                "tp_px": setup["tp_px"],
                "sl_px": setup["sl_px"],
                "opened_ms": ts_ms,
                "hours_held": 0.0,
                "cum_pnl_usd": 0.0,
                "cum_cost_usd": 0.0,
                "net_pnl_usd": 0.0,
            }
            bounce_opened += 1
            trade_rows.append(
                {
                    "ts_ms": ts_ms,
                    "sleeve": "h2_bounce",
                    "action": "PLACE_ALO",
                    "coin": coin,
                    "side": setup["side"],
                    "notional_usd": cfg.bounce_slot_notional_usd,
                    "price": setup["limit_px"],
                    "cost_usd": 0.0,
                    "net_pnl_usd": 0.0,
                    "reason": f"wall_${setup['wall_usd']/1e6:.1f}M@{setup['wall_dist_pct']:.1f}%",
                }
            )

    # 6. Finalize equity, Tier-0 idle-cash sweep, drawdown, and persist atomically
    tick_net_pnl = (
        tick_funding_usd + tick_settlement_price_pnl_usd + tick_bounce_pnl_usd + tick_reserve_yield_usd - tick_costs_usd
    )
    final_equity = round(as_float(state.get("equity_usd"), cfg.starting_capital_usd) + tick_net_pnl, 4)
    state["equity_usd"] = final_equity
    state["cum_funding_usd"] = round(as_float(state.get("cum_funding_usd")) + tick_funding_usd, 4)
    state["cum_settlement_price_pnl_usd"] = round(
        as_float(state.get("cum_settlement_price_pnl_usd")) + tick_settlement_price_pnl_usd, 4
    )
    state["cum_settlement_capture_usd"] = round(
        as_float(state.get("cum_settlement_capture_usd")) + tick_settlement_capture_usd, 4
    )
    state["cum_hedge_pnl_usd"] = round(as_float(state.get("cum_hedge_pnl_usd")) + tick_hedge_pnl_usd, 4)
    state["cum_bounce_pnl_usd"] = round(as_float(state.get("cum_bounce_pnl_usd")) + tick_bounce_pnl_usd, 4)
    state["cum_costs_usd"] = round(as_float(state.get("cum_costs_usd")) + tick_costs_usd, 4)
    state["settlement_trades_count"] = max(0, _int_safe(state.get("settlement_trades_count"), 0)) + settlement_trades
    state["closed_trade_returns_bps"] = closed_returns_bps[-1000:]
    state["closed_trades_count"] = max(0, _int_safe(state.get("settlement_trades_count"), 0)) + max(
        0, _int_safe(state.get("bounce_trades_count"), 0)
    )
    state["sharpe_ex_outliers"] = compute_sharpe_ex_outliers(state["closed_trade_returns_bps"])

    prev_beta_sum = max(0.0, as_float(state.get("unhedged_beta_sum_usd"), 0.0))
    prev_beta_cnt = max(0, _int_safe(state.get("unhedged_beta_samples"), 0))
    open_betas = [max(0.0, as_float(p.get("unhedged_beta_usd"), 0.0)) for p in settlement_positions.values()]
    state["open_unhedged_beta_usd"] = round(sum(open_betas) / len(open_betas), 4) if open_betas else 0.0
    if closed_unhedged_betas:
        new_beta_sum = prev_beta_sum + sum(closed_unhedged_betas)
        new_beta_cnt = prev_beta_cnt + len(closed_unhedged_betas)
        state["unhedged_beta_sum_usd"] = round(new_beta_sum, 4)
        state["unhedged_beta_samples"] = new_beta_cnt
        state["avg_unhedged_beta_usd"] = round(new_beta_sum / max(1, new_beta_cnt), 4)
    elif prev_beta_cnt > 0:
        state["avg_unhedged_beta_usd"] = round(prev_beta_sum / prev_beta_cnt, 4)
    elif open_betas:
        state["avg_unhedged_beta_usd"] = state["open_unhedged_beta_usd"]
    else:
        state["avg_unhedged_beta_usd"] = round(max(0.0, as_float(state.get("avg_unhedged_beta_usd"), 0.0)), 4)

    final_locked = _compute_locked_margin_usd(positions, settlement_positions, cfg)
    final_open_cnt = sum(1 for p in positions.values() if p.get("status") == "open") + len(settlement_positions)
    unallocated_cash = max(0.0, final_equity - final_locked)
    state["margin_locked_usd"] = round(final_locked, 2)
    state["idle_cash_usd"] = round(unallocated_cash, 2)
    state["reserve_sweep_enabled"] = bool(reserve_sweep_enabled)
    state["reserve_apr_pct"] = round(reserve_apr_pct, 2) if reserve_sweep_enabled else 0.0
    if reserve_sweep_enabled:
        post_sweep = compute_treasury_auto_sweep(
            final_equity,
            final_locked,
            final_open_cnt,
            margin_buffer_share=cfg.margin_buffer_share,
            prev_swept_treasury_usd=prev_swept,
            lending_apr_pct=reserve_apr_pct,
            dt_hours=0.0,
            accrue_yield=False,
            signal_triggered=bool(settlement_opened > 0 or bounce_opened > 0),
        )
        apply_treasury_auto_sweep_to_state(
            state,
            post_sweep,
            tick_idle_yield_usd=(0.0 if nav_guard_triggered else tick_reserve_yield_usd),
        )
        state["reserve_yield_usd"] = round(as_float(state.get("cum_idle_yield_usd")), 4)
        state["idle_cash_yield_usd"] = round(as_float(state.get("cum_idle_yield_usd")), 4)
    else:
        state["free_cash_usd"] = round(unallocated_cash, 2)
        state["swept_treasury_usd"] = 0.0
        state["swept_to_treasury_usd"] = 0.0
        state["pooled_treasury_usd"] = 0.0
        state["in_centralized_treasury"] = False
        state["treasury_lending_apr_pct"] = 0.0
        state["reserve_yield_usd"] = round(as_float(state.get("cum_idle_yield_usd")), 4)
        state["idle_cash_yield_usd"] = round(as_float(state.get("cum_idle_yield_usd")), 4)

    state["last_tick_ms"] = prev_ms if nav_guard_triggered else ts_ms
    state["last_idle_accrual_ms"] = last_idle_ms if nav_guard_triggered else ts_ms
    state["last_clamped_ms"] = ts_ms if nav_guard_triggered else 0
    state["nav_guard_triggered"] = nav_guard_triggered
    state["nav_guard_reason"] = nav_guard_reason
    state["nav_guard_pending_ms"] = nav_guard_pending
    state["nav_guard_pending_ret_pct"] = nav_guard_pending_ret
    state["positions"] = positions
    state["settlement_positions"] = settlement_positions
    state["seen_settlement_keys"] = seen_settlements[-500:]
    state["coin_loss_cooldown_until_ms"] = {k: v for k, v in coin_loss_cooldowns.items() if v > ts_ms}
    state["snapshot_observed_at_ms"] = snap_obs_ms
    _update_dd_and_leverage(state)
    summary = build_summary(state)
    state["summary"] = summary

    tick_row = {
        "ts_ms": ts_ms,
        "dt_hours": round(dt_hours, 3),
        "equity_usd": state["equity_usd"],
        "open_positions": len(positions),
        "gross_notional_usd": state["gross_notional_usd"],
        "tick_funding_usd": round(tick_funding_usd, 4),
        "tick_settlement_price_pnl_usd": round(tick_settlement_price_pnl_usd, 4),
        "tick_settlement_capture_usd": round(tick_settlement_capture_usd, 4),
        "tick_hedge_pnl_usd": round(tick_hedge_pnl_usd, 4),
        "tick_bounce_pnl_usd": round(tick_bounce_pnl_usd, 4),
        "tick_reserve_yield_usd": round(tick_reserve_yield_usd, 6),
        "tick_costs_usd": round(tick_costs_usd, 4),
        "tick_net_pnl_usd": round(tick_net_pnl, 4),
        "idle_cash_usd": state["idle_cash_usd"],
        "reserve_apr_pct": state["reserve_apr_pct"],
        "settlement_trades": settlement_trades,
        "bounce_opened": bounce_opened,
        "bounce_closed": bounce_closed,
        "nav_guard_triggered": nav_guard_triggered,
    }
    from hl_quant.hl_telemetry_diagnostics import stamp_strategy_tick_artifacts

    stamp_strategy_tick_artifacts(state, trade_rows, cfg=cfg, ts_ms=ts_ms, tick_rows=[tick_row])
    _append_parquet(state_dir / "ticks.parquet", [tick_row])
    _append_parquet(state_dir / "trades.parquet", trade_rows)
    write_json_atomic(state_path, state, json_default=None)

    return {
        "status": "ok",
        "tick": tick_row,
        "state": state,
        "summary": summary,
        "trades": trade_rows,
        "clusters_scanned": len(clusters),
        "funding_micro_scanned": len(funding_micro),
    }


def format_micro_alpha_paper_markdown(result: dict[str, Any]) -> str:
    st = result["state"]
    tk = result["tick"]
    sm = result.get("summary") or build_summary(st)
    ts = datetime.fromtimestamp(tk["ts_ms"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"# Micro-Alpha Paper Sleeve (:00 Settlement + H2 Bounce · {ts})",
        "",
        f"- **Equity:** `${sm['equity_usd']:,.2f}` (`{sm['return_pct']:+.3f}%` · Share `${sm['share_price']:.4f}` · MaxDD `{sm['max_dd_pct']:.2f}%`)",
        f"- **Open Orders/Positions:** `{sm['open_positions']}` · Leverage `{sm['leverage']:.2f}x` · Avg Unhedged Beta `${sm.get('avg_unhedged_beta_usd', 0.0):,.2f}`",
        f"- **Cumulative PnL:** `:00` Settlement `{sm['funding_pnl_usd']:+.2f}$` (Capture `{sm.get('settlement_capture_usd', 0.0):+.2f}$`, Hedge `{sm.get('hedge_pnl_usd', 0.0):+.2f}$`) + H2 Bounce `{st.get('cum_bounce_pnl_usd', 0.0):+.2f}$` + Tier-0 Reserve `{sm.get('reserve_yield_usd', 0.0):+.2f}$` (`{sm.get('reserve_apr_pct', 0.0):.2f}%` APR on `${sm.get('idle_cash_usd', 0.0):,.0f}`) - Costs `{sm['costs_usd']:.2f}$`",
        f"- **Activity:** Settlement Trades `{st.get('settlement_trades_count', 0)}` · Closed Bounces `{st.get('bounce_trades_count', 0)}`",
    ]
    if st.get("positions"):
        lines.extend(["", "| Coin | Status | Side | Wall ($M) | Limit Px | TP / SL | Net PnL |", "|---|---|---|---:|---:|---:|---:|"])
        for p in st["positions"].values():
            lines.append(
                f"| `{p['coin']}` | {p['status']} | {p['side']} | ${p['wall_usd']/1e6:.1f}M | "
                f"{p['limit_px']:.4f} | {p['tp_px']:.4f} / {p['sl_px']:.4f} | **{p['net_pnl_usd']:+.2f}$** |"
            )
    return "\n".join(lines) + "\n"


def format_micro_alpha_paper_telegram_rich_html(result: dict[str, Any]) -> str:
    st = result["state"]
    tk = result["tick"]
    sm = result.get("summary") or build_summary(st)
    ts = datetime.fromtimestamp(tk["ts_ms"] / 1000, tz=timezone.utc).strftime("%d.%m %H:%M UTC")
    dot = "🟢" if sm["return_pct"] >= 0 else "🔴"
    return (
        f"<h1>⚡ Micro-Alpha Paper (:00 + H2 Bounce) · {html.escape(ts)}</h1>"
        f"<p>{dot} <b>Equity:</b> ${sm['equity_usd']:,.2f} ({sm['return_pct']:+.3f}%)<br>"
        f"<b>Positions:</b> {sm['open_positions']} · Settlement {sm['funding_pnl_usd']:+.2f}$ · Costs -{sm['costs_usd']:.2f}$</p>"
    )
