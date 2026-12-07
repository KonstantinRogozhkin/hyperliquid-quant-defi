"""Pure mathematical MM toxicity, volatility, and DVOL guard estimators.

Zero external I/O, network, adapter, storage, or scheduler imports. All estimators
operate in O(1) per tick (or small bounded sliding window) using pure Python ``math``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

from hl_quant.domain.instruments import is_crypto_dvol_sensitive_coin

__all__ = [
    "EWMAVolatilityEstimator",
    "OrderFlowToxicityEstimator",
    "ToxicCoinEvictionConfig",
    "ToxicCoinEvictionDecision",
    "compute_informed_flow_surcharge",
    "evaluate_dvol_mm_guard",
    "evaluate_toxic_coin_eviction",
    "interpolate_depth_toxicity_bps",
]


def evaluate_dvol_mm_guard(
    btc_dvol: float | None,
    btc_dvol_24h_ratio: float | None = None,
    *,
    coin: str | None = None,
    warn_level: float = 60.0,
    halt_level: float = 75.0,
    spike_ratio: float = 1.15,
) -> tuple[bool, float, float, str | None]:
    """Evaluate MM-only Deribit BTC DVOL regime guard (strictly fail-open on missing/invalid inputs).

    When ``coin`` is provided and is a non-crypto TradFi HIP-3 asset (e.g. ``xyz:NVDA``,
    ``xyz:SILVER``), BTC DVOL never throttles or halts quoting.
    Returns ``(should_halt, spread_mult, inv_cap_scale, halt_or_regime_tag)``:
    - ``btc_dvol > 75`` -> halt quoting / flatten (`should_halt=True`, `inv_cap_scale=0.0`).
    - ``btc_dvol > 60`` or ``btc_dvol_24h_ratio > 1.15`` -> widen spreads `2.0x`, cut max inventory to `0.25x`.
    - Missing / non-finite / normal -> `(False, 1.0, 1.0, None)`.
    """
    if coin is not None and not is_crypto_dvol_sensitive_coin(coin):
        return False, 1.0, 1.0, None
    dvol_ok = btc_dvol is not None and math.isfinite(btc_dvol) and btc_dvol > 0.0
    ratio_ok = btc_dvol_24h_ratio is not None and math.isfinite(btc_dvol_24h_ratio) and btc_dvol_24h_ratio > 0.0
    if not dvol_ok and not ratio_ok:
        return False, 1.0, 1.0, None
    if dvol_ok and float(btc_dvol) > halt_level:  # type: ignore[arg-type]
        return True, 2.0, 0.0, f"btc_dvol_halt:{float(btc_dvol):.1f}>{halt_level:.0f}"  # type: ignore[arg-type]
    if (dvol_ok and float(btc_dvol) > warn_level) or (ratio_ok and float(btc_dvol_24h_ratio) > spike_ratio):  # type: ignore[arg-type]
        return False, 2.0, 0.25, "btc_dvol_elevated"
    return False, 1.0, 1.0, None


class EWMAVolatilityEstimator:
    """Online time-aware EWMA realized volatility estimator (returns horizon sigma in bps)."""

    def __init__(
        self,
        *,
        horizon_sec: float = 60.0,
        half_life_sec: float = 30.0,
        default_sigma_bps: float = 10.0,
        min_sample_sec: float = 1.0,
    ) -> None:
        self.horizon_sec = max(1.0, float(horizon_sec))
        self.half_life_sec = max(1.0, float(half_life_sec))
        self.default_sigma_bps = max(0.5, float(default_sigma_bps))
        self.min_sample_sec = max(0.05, float(min_sample_sec))
        self._last_ms: int | None = None
        self._last_mid: float | None = None
        # Initialize per-second variance from default horizon sigma
        self._var_per_sec: float = (self.default_sigma_bps**2) / self.horizon_sec
        self._obs_count: int = 0

    def update(self, ts_ms: int, mid_px: float) -> float:
        if not math.isfinite(mid_px) or mid_px <= 0:
            return self.sigma_tau_bps
        t_cur = int(ts_ms)
        if self._last_ms is not None and t_cur <= self._last_ms:
            return self.sigma_tau_bps
        if self._last_ms is not None and self._last_mid is not None and self._last_mid > 0:
            dt_sec = (t_cur - self._last_ms) / 1000.0
            if dt_sec < self.min_sample_sec:
                # Bucket sub-second bbo ticks to >= min_sample_sec (matching 1s calibration sampling)
                # so 50-200ms bid-ask bounce does not inflate realized variance 3-4x.
                return self.sigma_tau_bps
            ret_bps = math.log(mid_px / self._last_mid) * 1e4
            # Winsorize extreme single-tick outliers at 200 bps / sqrt(s)
            inst_var = min((ret_bps**2) / max(dt_sec, 0.05), 40_000.0)
            alpha = 1.0 - math.exp(-math.log(2.0) * dt_sec / self.half_life_sec)
            alpha = min(max(alpha, 0.0), 0.50)
            self._var_per_sec = (1.0 - alpha) * self._var_per_sec + alpha * inst_var
            self._obs_count += 1
        self._last_ms = t_cur
        self._last_mid = float(mid_px)
        return self.sigma_tau_bps

    @property
    def sigma_tau_bps(self) -> float:
        est = math.sqrt(max(self._var_per_sec, 1e-8) * self.horizon_sec)
        # Smooth cold-start blend for the first 5 ticks
        w = min(1.0, self._obs_count / 5.0)
        return w * est + (1.0 - w) * self.default_sigma_bps


class OrderFlowToxicityEstimator:
    """Rolling trade-flow imbalance (VPIN proxy) over public ``trades`` stream.

    Detects one-sided aggressive sweeps before fills accumulate adverse markout:
    ``vpin = |V_buy - V_sell| / (V_buy + V_sell)`` in ``[0, 1]`` once rolling notional
    reaches ``min_volume_usd``.
    """

    def __init__(self, *, window_sec: float = 15.0, min_volume_usd: float = 2_500.0) -> None:
        self.window_ms = max(1_000, int(round(window_sec * 1000.0)))
        self.min_volume_usd = max(1.0, float(min_volume_usd))
        self._events: list[tuple[int, float, float]] = []  # (ts_ms, buy_usd, sell_usd)

    def _prune(self, now_ms: int) -> None:
        cutoff = now_ms - self.window_ms
        if self._events and self._events[0][0] < cutoff:
            self._events = [e for e in self._events if e[0] >= cutoff]

    def update(self, ts_ms: int, side: str, notional_usd: float) -> None:
        if not math.isfinite(notional_usd) or notional_usd <= 0:
            return
        s = str(side).upper()
        if s in {"B", "BUY"}:
            self._events.append((int(ts_ms), float(notional_usd), 0.0))
        elif s in {"A", "S", "SELL"}:
            self._events.append((int(ts_ms), 0.0, float(notional_usd)))
        self._prune(int(ts_ms))

    def vpin(self, now_ms: int) -> float:
        self._prune(int(now_ms))
        buy_v = sum(e[1] for e in self._events)
        sell_v = sum(e[2] for e in self._events)
        tot = buy_v + sell_v
        if tot < self.min_volume_usd:
            return 0.0
        return abs(buy_v - sell_v) / tot

    def signed_vpin(self, now_ms: int) -> float:
        """Signed trade-flow imbalance ``(V_buy - V_sell) / (V_buy + V_sell)`` in ``[-1, 1]``."""
        self._prune(int(now_ms))
        buy_v = sum(e[1] for e in self._events)
        sell_v = sum(e[2] for e in self._events)
        tot = buy_v + sell_v
        if tot < self.min_volume_usd:
            return 0.0
        return (buy_v - sell_v) / tot


def compute_informed_flow_surcharge(
    *,
    signed_vpin: float = 0.0,
    rolling_markout_5s_bps: float | None = None,
    lead_impulse_bps: float = 0.0,
    expected_adverse_move_bps: float = 4.0,
    max_alpha_tox: float = 0.80,
) -> tuple[float, float, float]:
    """Compute continuous Broker-Trader informed-flow share and asymmetric half-spread surcharges.

    Derives an informed-flow probability ``alpha_tox in [0, max_alpha_tox]`` from signed VPIN,
    rolling post-fill markout, and CEX lead-lag impulse, then maps the analytical adverse-selection
    term ``(alpha_tox / (1 - alpha_tox)) * E[Delta S_adv]`` asymmetrically onto the vulnerable side
    while keeping the passive inventory-unloading side closer to BBO.
    """
    sv = max(-1.0, min(1.0, float(signed_vpin))) if math.isfinite(signed_vpin) else 0.0
    li = float(lead_impulse_bps) if math.isfinite(lead_impulse_bps) else 0.0
    mk_neg = (
        max(0.0, -float(rolling_markout_5s_bps))
        if (rolling_markout_5s_bps is not None and math.isfinite(rolling_markout_5s_bps))
        else 0.0
    )
    cap_alpha = min(0.95, max(0.05, float(max_alpha_tox)))
    raw_alpha = 0.55 * abs(sv) + 0.35 * min(1.0, mk_neg / 12.0) + 0.25 * min(1.0, abs(li) / 6.0)
    alpha_tox = min(cap_alpha, max(0.0, raw_alpha))
    if alpha_tox <= 1e-9:
        return 0.0, 0.0, 0.0

    base_surcharge = (alpha_tox / max(1.0 - alpha_tox, 0.05)) * max(0.0, float(expected_adverse_move_bps))
    # Signed directional pressure in [-1, +1]: > 0 means toxic buy flow (ask vulnerable), < 0 sell flow (bid vulnerable)
    dir_raw = 0.65 * sv + 0.35 * max(-1.0, min(1.0, li / 4.0))
    d_flow = max(-1.0, min(1.0, dir_raw))
    if d_flow >= 0.0:
        ask_add = base_surcharge * (1.0 + d_flow)
        bid_add = base_surcharge * max(0.0, 1.0 - d_flow) * 0.35
    else:
        bid_add = base_surcharge * (1.0 + abs(d_flow))
        ask_add = base_surcharge * max(0.0, 1.0 - abs(d_flow)) * 0.35
    return round(alpha_tox, 4), round(bid_add, 4), round(ask_add, 4)


def interpolate_depth_toxicity_bps(
    depth_bps: float,
    toxicity_by_depth_bps: dict[str, float] | dict[float, float] | None,
) -> float:
    """Linearly interpolate expected adverse markout toxicity (bps) at quote depth ``depth_bps``."""
    if not toxicity_by_depth_bps or not math.isfinite(depth_bps):
        return 0.0
    pts: list[tuple[float, float]] = []
    for k, v in toxicity_by_depth_bps.items():
        try:
            kd = float(k)
            kv = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(kd) and math.isfinite(kv):
            pts.append((kd, kv))
    if not pts:
        return 0.0
    pts.sort(key=lambda item: item[0])
    carried: list[tuple[float, float]] = []
    last_pos = 0.0
    for kd, kv in pts:
        if kv <= 0.0 and last_pos > 0.0:
            kv = last_pos
        elif kv > 0.0:
            last_pos = max(last_pos, kv)
        carried.append((kd, kv))
    pts = carried
    if depth_bps <= pts[0][0]:
        return pts[0][1]
    if depth_bps >= pts[-1][0]:
        return pts[-1][1]
    for (d0, v0), (d1, v1) in zip(pts[:-1], pts[1:]):
        if d0 <= depth_bps <= d1:
            if d1 - d0 <= 1e-12:
                return v0
            t = (depth_bps - d0) / (d1 - d0)
            return v0 + t * (v1 - v0)
    return pts[-1][1]


@dataclass(frozen=True, slots=True)
class ToxicCoinEvictionConfig:
    """Thresholds for rolling 60s markout toxic-coin auto-eviction."""

    max_negative_markout_60s_bps: float = -10.0
    min_fills: int = 2
    max_adverse_fill_share: float = 0.75
    cooldown_minutes: int = 240
    severe_markout_60s_bps: float = -30.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ToxicCoinEvictionDecision:
    """Deterministic auto-eviction evaluation result for a single MM market."""

    coin: str
    evicted: bool
    reason: str
    vw_markout_60s_bps: float
    vw_markout_1s_bps: float
    fills: int
    adverse_fill_share: float
    cooldown_minutes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_toxic_coin_eviction(
    coin: str,
    *,
    vw_markout_60s_bps: float,
    vw_markout_1s_bps: float = 0.0,
    fills: int = 0,
    adverse_fills: int = 0,
    config: ToxicCoinEvictionConfig | None = None,
) -> ToxicCoinEvictionDecision:
    """Evaluate whether a coin should be evicted from MM quoting due to 60s adverse drift.

    Evicts when any of the following hold:
    1. ``fills >= 1`` and ``vw_markout_60s_bps <= config.severe_markout_60s_bps``
    2. ``fills >= config.min_fills`` and ``vw_markout_60s_bps <= config.max_negative_markout_60s_bps``
    3. ``fills >= config.min_fills`` and ``adverse_fills / fills >= config.max_adverse_fill_share``
       with ``vw_markout_60s_bps < 0.0``
    """
    cfg = config if config is not None else ToxicCoinEvictionConfig()
    coin_clean = str(coin or "").strip()
    n_fills = max(0, int(fills))
    n_adv = max(0, min(n_fills, int(adverse_fills))) if n_fills > 0 else 0
    adv_share = round(n_adv / n_fills, 4) if n_fills > 0 else 0.0
    mk60 = float(vw_markout_60s_bps) if math.isfinite(vw_markout_60s_bps) else 0.0
    mk1 = float(vw_markout_1s_bps) if math.isfinite(vw_markout_1s_bps) else 0.0
    min_fills = max(1, int(cfg.min_fills))
    cooldown = max(0, int(cfg.cooldown_minutes))

    evicted = False
    reason = "ok"
    if n_fills >= 1 and mk60 <= cfg.severe_markout_60s_bps:
        evicted = True
        reason = f"severe_markout_60s:{mk60:.2f}bps<={cfg.severe_markout_60s_bps:.1f}bps"
    elif n_fills >= min_fills and mk60 <= cfg.max_negative_markout_60s_bps:
        evicted = True
        reason = f"toxic_markout_60s:{mk60:.2f}bps<={cfg.max_negative_markout_60s_bps:.1f}bps"
    elif n_fills >= min_fills and adv_share >= cfg.max_adverse_fill_share and mk60 < 0.0:
        evicted = True
        reason = f"high_adverse_fill_share:{adv_share:.2f}>={cfg.max_adverse_fill_share:.2f}"

    return ToxicCoinEvictionDecision(
        coin=coin_clean,
        evicted=evicted,
        reason=reason,
        vw_markout_60s_bps=round(mk60, 4),
        vw_markout_1s_bps=round(mk1, 4),
        fills=n_fills,
        adverse_fill_share=adv_share,
        cooldown_minutes=cooldown if evicted else 0,
    )
