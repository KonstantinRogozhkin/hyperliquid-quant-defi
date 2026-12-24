"""Cross-venue lead-lag estimators and the hourly funding settlement overlay."""

from __future__ import annotations

import math
from typing import Any


BASIS_MAX_AGE_HALF_LIVES = 3.0


class LeadLagEstimator:
    """Tracks cross-exchange CEX (Binance Futures) lead-lag impulse net of slow structural basis."""

    def __init__(self, *, basis_half_life_sec: float = 45.0, max_cex_age_ms: int = 5_000) -> None:
        self.basis_half_life_sec = max(5.0, float(basis_half_life_sec))
        self.max_cex_age_ms = int(max_cex_age_ms)
        self._cex_mid: float = 0.0
        self._cex_ms: int = 0
        self._basis_bps: float | None = None
        self._last_update_ms: int | None = None

    def update_cex(self, ts_ms: int, cex_mid: float) -> None:
        if math.isfinite(cex_mid) and cex_mid > 0:
            self._cex_mid = float(cex_mid)
            self._cex_ms = int(ts_ms)

    def clear_cex(self) -> None:
        """Invalidate cached CEX mid immediately on WebSocket disconnect so reconnects never hallucinate shocks."""
        self._cex_mid = 0.0
        self._cex_ms = 0

    def impulse_bps(self, ts_ms: int, hl_mid: float) -> float:
        """Return instantaneous CEX-minus-HL move (bps) net of slow EWMA cross-venue basis."""
        if self._cex_mid <= 0 or hl_mid <= 0 or (ts_ms - self._cex_ms) > self.max_cex_age_ms:
            return 0.0
        raw_bps = (self._cex_mid - hl_mid) / hl_mid * 1e4
        # Ignore insane stale/mismatched symbols (> 5%)
        if abs(raw_bps) > 500.0:
            return 0.0
        dt_sec = max(0.0, (ts_ms - (self._last_update_ms if self._last_update_ms is not None else ts_ms)) / 1000.0)
        # After a gap (15-minute paper cadence, a CEX disconnect) the old basis says nothing: the difference to it
        # is basis drift, not a CEX move. Start from the current one.
        if self._basis_bps is None or dt_sec > BASIS_MAX_AGE_HALF_LIVES * self.basis_half_life_sec:
            self._basis_bps = raw_bps
            self._last_update_ms = int(ts_ms)
            return 0.0
        impulse = raw_bps - self._basis_bps
        alpha = 1.0 - math.exp(-math.log(2.0) * dt_sec / self.basis_half_life_sec)
        self._basis_bps = (1.0 - alpha) * self._basis_bps + alpha * raw_bps
        self._last_update_ms = int(ts_ms)
        return impulse


class CrossVenueLeadLagGuard:
    """Multi-coin cross-venue / cross-builder lead-lag guard for sub-second MM quote protection."""

    def __init__(
        self,
        *,
        pull_threshold_bps: float = 1.0,
        basis_half_life_sec: float = 45.0,
        max_ref_age_ms: int = 5_000,
    ) -> None:
        self.pull_threshold_bps = max(0.0, float(pull_threshold_bps))
        self.basis_half_life_sec = max(5.0, float(basis_half_life_sec))
        self.max_ref_age_ms = max(250, int(max_ref_age_ms))
        self._estimators: dict[str, LeadLagEstimator] = {}

    def _get(self, coin: str) -> LeadLagEstimator:
        est = self._estimators.get(coin)
        if est is None:
            est = LeadLagEstimator(
                basis_half_life_sec=self.basis_half_life_sec,
                max_cex_age_ms=self.max_ref_age_ms,
            )
            self._estimators[coin] = est
        return est

    def update_reference(self, coin: str, ts_ms: int, ref_mid: float) -> None:
        if math.isfinite(ref_mid) and ref_mid > 0.0:
            self._get(coin).update_cex(int(ts_ms), float(ref_mid))

    def clear_reference(self, coin: str) -> None:
        est = self._estimators.get(coin)
        if est is not None:
            est.clear_cex()

    def clear_all(self) -> None:
        for est in self._estimators.values():
            est.clear_cex()

    def is_active(self, coin: str, ts_ms: int) -> bool:
        est = self._estimators.get(coin)
        return bool(est is not None and est._cex_mid > 0.0 and (int(ts_ms) - est._cex_ms) <= est.max_cex_age_ms)

    def basis_bps(self, coin: str) -> float | None:
        est = self._estimators.get(coin)
        return est._basis_bps if est is not None else None

    def evaluate(self, coin: str, ts_ms: int, hl_mid: float) -> tuple[float, bool]:
        """Return ``(lead_impulse_bps, should_pull_exposed_side)`` for ``coin``."""
        est = self._estimators.get(coin)
        if est is None:
            return 0.0, False
        imp = est.impulse_bps(int(ts_ms), float(hl_mid))
        pulled = bool(self.pull_threshold_bps > 0.0 and abs(imp) >= self.pull_threshold_bps)
        return imp, pulled

    def to_dict(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for coin, est in self._estimators.items():
            if est._basis_bps is not None:
                out[coin] = {
                    "basis_bps": round(float(est._basis_bps), 6),
                    "last_update_ms": int(est._last_update_ms or 0),
                }
        return out

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict):
            return
        for coin, entry in state.items():
            if not isinstance(entry, dict):
                continue
            b_raw = entry.get("basis_bps")
            if b_raw is None:
                continue
            try:
                b_val = float(b_raw)
            except (TypeError, ValueError):
                continue
            if math.isfinite(b_val):
                est = self._get(str(coin))
                est._basis_bps = b_val
                est._last_update_ms = int(entry.get("last_update_ms") or 0) or None


def compute_funding_settlement_overlay_bps(
    ts_ms: int,
    funding_apr_pct: float,
    *,
    apr_threshold: float = 25.0,
    skew_bps: float = 2.5,
) -> float:
    """Return fair-price tilt (bps) during Hyperliquid's ``:59 -> :05`` hourly funding window.

    Based on the 17-day / 17,874-event OOS study (``hl_funding_settlement_study.py``):
    extreme negative funding (``APR <= -25%``) exhibits a statistically significant ``-2.3..-3.8 bps``
    post-``:00`` harvester unwind drop, and overheated positive funding (``APR >= +25%``) leans
    bearish across settlement. Shifting MM quotes downward during ``:59 -> :05`` captures this
    execution-timing edge with zero additional fees.
    """
    if skew_bps <= 0 or not math.isfinite(funding_apr_pct):
        return 0.0
    sec_in_hour = (int(ts_ms) // 1000) % 3600
    thr = abs(apr_threshold)
    sk = abs(skew_bps)
    if sec_in_hour >= 3540:  # :59:00 .. :59:59 UTC (pre-settlement: collect funding, avoid paying it!)
        if funding_apr_pct <= -thr:
            return +sk  # shorts pay longs at :00 -> tilt fair price UP to discourage new shorts & favor long fills
        if funding_apr_pct >= thr:
            return -sk  # longs pay shorts at :00 -> tilt fair price DOWN to discourage new longs & favor short fills
        return 0.0
    if sec_in_hour < 300:  # :00:00 .. :04:59 UTC (post-settlement harvester unwind drop)
        if funding_apr_pct <= -thr or funding_apr_pct >= thr:
            return -sk
    return 0.0
