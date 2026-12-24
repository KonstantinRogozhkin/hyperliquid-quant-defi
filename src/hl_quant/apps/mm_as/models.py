"""Session summary, calibration result and inventory ledger shared by the simulator, the paper and the live loops."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class MMSessionSummary:
    mode: str
    coin: str
    started_ms: int
    ended_ms: int
    ticks_observed: int
    quotes_placed: int
    quotes_cancelled: int
    requotes_skipped_deadband: int
    fills_count: int
    buy_fills: int
    sell_fills: int
    volume_usd: float
    maker_share_pct: float
    start_inventory_sz: float
    end_inventory_sz: float
    max_abs_inventory_usd: float
    avg_half_spread_bps: float
    avg_sigma_tau_bps: float
    realized_spread_pnl_usd: float
    inventory_mtm_pnl_usd: float
    fees_usd: float
    net_pnl_usd: float
    vw_markout_5s_bps: float | None
    vw_markout_30s_bps: float | None
    halt_events: list[str]
    final_cleanup_cancelled: int
    flattened_exit_sz: float = 0.0
    bbo_ticks_observed: int = 0
    quotes_modified: int = 0
    lead_pulls: int = 0
    dead_man_refreshes: int = 0
    urgent_cancels: int = 0
    api_requests_per_usd_vol: float = 0.0
    vpin_widen_events: int = 0
    rate_limit_throttles: int = 0
    mempool_priority_eligible: bool = True
    # True when shutdown could not confirm every MM order was cancelled, so the exchange-side
    # Dead Man's Switch was intentionally left armed to sweep the leftovers.
    dms_left_armed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ArrivalCalibrationResult:
    """Empirical Avellaneda–Stoikov arrival-intensity fit ``lambda(delta) = A * exp(-kappa * delta)``."""

    coin: str
    duration_sec: float
    l2_ticks: int
    trades_count: int
    empirical_sigma_1s_bps: float
    empirical_sigma_tau_bps: float
    horizon_sec: float
    median_book_spread_bps: float
    kappa_per_bp: float
    arrival_a_per_sec: float
    r2_fit: float
    implied_min_half_spread_bps: float
    depth_curve: list[dict[str, float]]
    # 1/kappa alone (adverse-selection term) — the old ``implied_min_half_spread_bps``.
    adverse_term_bps: float = 0.0
    maker_fee_bps: float = 0.0
    n_windows: int = 0
    fit_points: int = 0
    observed_at_ms: int = 0
    # False when the sample is too short / too thin for the kappa fit to be trusted.
    calibration_ok: bool = False
    kappa_non_adverse_per_bp: float = 0.0
    arrival_a_non_adverse_per_sec: float = 0.0
    adverse_fill_share: float = 0.0
    toxicity_by_depth_bps: dict[str, float] = field(default_factory=dict)
    adverse_horizon_sec: float = 0.0
    is_growth_mode: bool = False
    toxic_at_calibration: bool = False
    calibration_reject_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _InventoryLedger:
    """Exact average-cost inventory & realized-vs-MTM PnL tracker."""

    def __init__(self, start_sz: float = 0.0, start_px: float = 0.0, maker_fee_bps: float = 1.5) -> None:
        self.start_sz = float(start_sz)
        self.net_sz = 0.0  # MM session delta inventory (isolated from pre-existing holdings)
        self.avg_entry_px = float(start_px)
        self.realized_pnl_usd = 0.0
        self.fees_usd = 0.0
        self.maker_fee_bps = float(maker_fee_bps)
        self.volume_usd = 0.0
        self.buy_fills = 0
        self.sell_fills = 0
        self.max_abs_inv_usd = 0.0

    def on_fill(self, side: str, px: float, sz: float, *, fee_usd: float | None = None) -> None:
        if sz <= 0 or px <= 0:
            return
        notional = px * sz
        self.volume_usd += notional
        fee = float(fee_usd) if fee_usd is not None else notional * self.maker_fee_bps * 1e-4
        self.fees_usd += fee
        signed = sz if side == "buy" else -sz
        if side == "buy":
            self.buy_fills += 1
        else:
            self.sell_fills += 1

        prev = self.net_sz
        if abs(prev) < 1e-12 or (prev > 0 and signed > 0) or (prev < 0 and signed < 0):
            # Increasing or opening inventory
            new_sz = prev + signed
            self.avg_entry_px = (abs(prev) * self.avg_entry_px + sz * px) / abs(new_sz)
            self.net_sz = new_sz
        else:
            # Reducing or flipping inventory
            close_sz = min(abs(prev), sz)
            direction = 1.0 if prev > 0 else -1.0
            self.realized_pnl_usd += direction * (px - self.avg_entry_px) * close_sz
            new_sz = prev + signed
            if abs(new_sz) < 1e-12:
                self.net_sz = 0.0
                self.avg_entry_px = 0.0
            elif (prev > 0 and new_sz < 0) or (prev < 0 and new_sz > 0):
                self.net_sz = new_sz
                self.avg_entry_px = px
            else:
                self.net_sz = new_sz
        self.max_abs_inv_usd = max(self.max_abs_inv_usd, abs(self.net_sz) * px)

    def unrealized_pnl_usd(self, mid_px: float) -> float:
        if abs(self.net_sz) < 1e-12 or mid_px <= 0:
            return 0.0
        return self.net_sz * (mid_px - self.avg_entry_px)

    def net_pnl_usd(self, mid_px: float) -> float:
        return self.realized_pnl_usd + self.unrealized_pnl_usd(mid_px) - self.fees_usd


def should_requote_side(
    desired_px: float | None,
    desired_sz: float,
    resting: tuple[float, float] | tuple[float, float, bool] | None,
    *,
    mid_px: float,
    threshold_bps: float,
    desired_reduce_only: bool | None = None,
) -> bool:
    """Return True if a resting quote must be cancelled/replaced (respecting queue-preserving deadband)."""
    if desired_px is None or desired_sz <= 0:
        return resting is not None
    if resting is None:
        return True
    rest_px, rest_sz = float(resting[0]), float(resting[1])
    if desired_reduce_only is not None and len(resting) >= 3 and bool(resting[2]) != bool(desired_reduce_only):
        return True
    if mid_px <= 0:
        return True
    px_diff_bps = abs(desired_px - rest_px) / mid_px * 1e4
    if px_diff_bps >= threshold_bps:
        return True
    sz_diff_rel = abs(desired_sz - rest_sz) / max(desired_sz, rest_sz, 1e-12)
    return sz_diff_rel >= 0.25


def _compute_vw_markout(fills: list[dict[str, Any]], mids_series: list[tuple[int, float]], horizon_ms: int) -> float | None:
    """Compute volume-weighted signed post-fill markout (bps) at ``fill_ms + horizon_ms``."""
    if not fills or not mids_series:
        return None
    ts_arr = np.array([t for t, _ in mids_series], dtype=np.int64)
    mid_arr = np.array([m for _, m in mids_series], dtype=np.float64)
    if len(ts_arr) > 1 and np.any(ts_arr[1:] < ts_arr[:-1]):
        order = np.argsort(ts_arr, kind="mergesort")
        ts_arr = ts_arr[order]
        mid_arr = mid_arr[order]
    num = 0.0
    den = 0.0
    for fl in fills:
        t0 = int(fl["ts_ms"])
        target_t = t0 + horizon_ms
        idx = int(np.searchsorted(ts_arr, target_t, side="left"))
        if idx >= len(ts_arr):
            continue
        future_mid = float(mid_arr[idx])
        px = float(fl["px"])
        notional = float(fl["notional_usd"])
        if px <= 0 or future_mid <= 0 or notional <= 0:
            continue
        sgn = 1.0 if fl["side"] == "buy" else -1.0
        mk_bps = sgn * (future_mid - px) / px * 1e4
        num += mk_bps * notional
        den += notional
    return round(num / den, 2) if den > 0 else None
