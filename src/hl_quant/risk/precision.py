"""Pure Hyperliquid tick/size precision, child-slice resilience, and order pricing math.

Zero I/O, network, SQLite, or outer-layer imports: all helpers are pure deterministic
numerical functions operating on floats, ints, ``AssetSpec``, and ``PlannedOrder``.
"""

from __future__ import annotations

import math
from typing import Any

from hl_quant.risk.violations import AssetSpec, PlannedOrder

_POW10: tuple[float, ...] = (1.0, 10.0, 100.0, 1_000.0, 10_000.0, 100_000.0, 1_000_000.0)


def safe_int(raw: Any) -> int | None:
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _safe_finite_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool) or type(val).__name__ in ("bool", "bool_"):
        return default
    try:
        x = float(val)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def round_hl_price(px: float, sz_decimals: int, *, side: str = "buy") -> float:
    """Round price to Hyperliquid perp precision: <=5 significant figures and <= 6 - szDecimals decimals.

    For post-only safety, buys round down (never cross ask) and sells round up (never cross bid).
    """
    if not math.isfinite(px) or px <= 0.0:
        raise ValueError(f"invalid price {px}")
    max_dec = 6 - int(sz_decimals)
    if max_dec < 0:
        max_dec = 0
    if px >= 100_000.0:
        # Integer prices are always allowed regardless of sig figs
        return float(math.floor(px) if side == "buy" else math.ceil(px))
    magnitude = math.floor(math.log10(px))
    sig_dec = 4 - magnitude  # 5 significant digits total
    if sig_dec < 0:
        sig_dec = 0
    decimals = max_dec if max_dec < sig_dec else sig_dec
    factor = _POW10[decimals] if decimals <= 6 else 10.0**decimals
    if side == "buy":
        rounded = math.floor(px * factor + 1e-12) / factor
        if rounded <= 0.0:
            raise ValueError(f"price {px} rounds to 0 at sz_decimals={sz_decimals}")
        return rounded
    return math.ceil(px * factor - 1e-12) / factor


def round_hl_size(sz: float, sz_decimals: int) -> float:
    """Round base-asset size down to ``sz_decimals`` decimal places."""
    if not math.isfinite(sz) or sz <= 0.0:
        return 0.0
    sz_d = int(sz_decimals)
    factor = _POW10[sz_d] if 0 <= sz_d <= 6 else 10.0**sz_d
    return math.floor(sz * factor + 1e-12) / factor


def _size_within_cap(sz: float, px: float, cap_usd: float, sz_decimals: int) -> float:
    """``sz``, cut to what ``cap_usd`` buys at ``px`` (0 disables the cap)."""
    if cap_usd <= 0.0 or px <= 0.0 or sz * px <= cap_usd + 1e-9:
        return sz
    return round_hl_size(cap_usd / px, sz_decimals)


def _round_hl_ioc_price(px: float, sz_decimals: int, *, side: str = "buy") -> float:
    """Round an IOC crossing price to Hyperliquid precision aggressively (ceil for buy, floor for sell)."""
    # ``round_hl_price`` uses floor for buy and ceil for sell (post-only safe). Inverting the
    # rounding direction lets IOC orders cross the target tick instead of backing away passively.
    return round_hl_price(px, sz_decimals, side=("sell" if side == "buy" else "buy"))


def _ioc_cross_price(
    side: str,
    bid: float,
    ask: float,
    sz_decimals: int,
    *,
    collar_bps: float = 5.0,
    ref_px: float = 0.0,
    max_oracle_dev_pct: float = 0.0,
) -> float:
    """Compute an aggressive, oracle-bounded IOC limit price with controlled slippage collar."""
    eff_bps = max(0.0, float(collar_bps)) if math.isfinite(float(collar_bps)) else 0.0
    if side == "buy":
        base_px = float(ask)
        raw_px = base_px * (1.0 + eff_bps / 10_000.0)
        if ref_px > 0.0 and math.isfinite(ref_px) and max_oracle_dev_pct > 0.0:
            oracle_cap = ref_px * (1.0 + float(max_oracle_dev_pct) / 100.0)
            if oracle_cap >= base_px:
                raw_px = min(raw_px, oracle_cap)
            else:
                raw_px = base_px
    else:
        base_px = float(bid)
        raw_px = base_px * max(0.01, 1.0 - eff_bps / 10_000.0)
        if ref_px > 0.0 and math.isfinite(ref_px) and max_oracle_dev_pct > 0.0:
            oracle_floor = ref_px * max(0.01, 1.0 - float(max_oracle_dev_pct) / 100.0)
            if oracle_floor <= base_px:
                raw_px = max(raw_px, oracle_floor)
            else:
                raw_px = base_px
    return _round_hl_ioc_price(raw_px, sz_decimals, side=side)


def compute_resilience_child_slice_plan(
    delta_usd: float,
    top5_depth_usd: float,
    *,
    replenishment_half_life_sec: float = 2.0,
    base_max_child_usd: float = 1_000.0,
    min_order_usd: float = 15.0,
    sigma_bps: float = 15.0,
    eta: float = 0.5,
) -> tuple[float, float, float]:
    """Compute depth-adaptive child slice cap, inter-slice replenishment pause, and concave impact (bps).

    Follows De Carvalho et al. (2026) trading under market resistance and concave impact:
    limits each child slice to at most 20% of visible top-5 L2 depth (floored at ``min_order_usd``)
    and paces multi-slice sequences by ``0.75 * replenishment_half_life_sec`` so book liquidity
    recovers between slices.
    """
    d_usd = max(0.0, float(delta_usd)) if math.isfinite(delta_usd) else 0.0
    depth = max(0.0, float(top5_depth_usd)) if math.isfinite(top5_depth_usd) else 0.0
    floor_usd = max(1.0, float(min_order_usd))
    cap_usd = max(floor_usd, float(base_max_child_usd))
    if depth > 0.0:
        adaptive_cap = max(floor_usd, min(cap_usd, 0.20 * depth))
    else:
        adaptive_cap = cap_usd
    n_est = max(1, int(math.ceil(d_usd / max(adaptive_cap, 1.0)))) if d_usd > 0.0 else 1
    slice_usd = d_usd / n_est if d_usd > 0.0 else 0.0
    pause_sec = round(0.75 * max(0.0, float(replenishment_half_life_sec)), 3) if n_est > 1 else 0.0
    eff_eta = min(0.85, max(0.35, float(eta)))
    if slice_usd > 0.0 and depth > 0.0:
        impact_bps = round(max(0.0, float(sigma_bps)) * ((slice_usd / depth) ** eff_eta), 3)
    else:
        impact_bps = 0.0
    return round(adaptive_cap, 2), pause_sec, impact_bps


def _minimal_hl_tick(px: float, sz_decimals: int) -> float:
    max_dec = max(0, 6 - int(sz_decimals))
    dec_step = 10.0 ** (-max_dec)
    if px >= 100_000.0:
        return max(1.0, dec_step)
    sig_exp = int(math.floor(math.log10(px))) - 4
    sig_step = 10.0**sig_exp
    return max(dec_step, sig_step)


def compute_kappa_alo_passive_px(
    side: str,
    bid: float,
    ask: float,
    sz_decimals: int,
    *,
    kappa_per_bp: float | None = None,
    sigma_1s_bps: float | None = None,
) -> float:
    """Compute a post-only ALO price cushioned behind BBO using empirical ``kappa_per_bp``."""
    anchor = min(bid, ask) if side == "buy" else max(bid, ask)
    if kappa_per_bp is not None and math.isfinite(kappa_per_bp) and kappa_per_bp > 0.0:
        base_bps = 1.0 / max(float(kappa_per_bp), 0.25)
        vol_adj = (
            0.25 * float(sigma_1s_bps or 0.0) if (sigma_1s_bps is not None and math.isfinite(sigma_1s_bps)) else 0.0
        )
        offset_bps = min(2.5, max(0.5, base_bps + vol_adj))
        if side == "buy":
            raw_px = anchor * (1.0 - offset_bps * 1e-4)
        else:
            raw_px = anchor * (1.0 + offset_bps * 1e-4)
    else:
        raw_px = anchor
    px = round_hl_price(raw_px, sz_decimals, side=side)
    # Never cross or lock opposite BBO (post-only ALO safety)
    if side == "buy" and px >= ask:
        cur = min(px, ask)
        for _ in range(16):
            step = _minimal_hl_tick(cur, sz_decimals)
            cand_raw = cur - step
            if cand_raw <= 0.0:
                break
            cand = round_hl_price(cand_raw, sz_decimals, side="buy")
            if cand < ask:
                return cand
            cur = cand if cand < cur else cand_raw
    elif side == "sell" and px <= bid:
        cur = max(px, bid)
        for _ in range(16):
            step = _minimal_hl_tick(cur, sz_decimals)
            cand_raw = cur + step
            cand = round_hl_price(cand_raw, sz_decimals, side="sell")
            if cand > bid:
                return cand
            cur = cand if cand > cur else cand_raw
    return px


def _collared_reduce_only_px(
    side: str,
    bid: float,
    ask: float,
    sz_decimals: int,
    *,
    ref_px: float | None = None,
    max_collar_pct: float = 3.0,
    apply_collar: bool = True,
) -> float:
    """Passive ALO close price bounded within ``max_collar_pct`` of oracle when margin is healthy.

    Prevents a stop/de-risk close from dumping into an empty Testnet book 25-30% off fair value
    (e.g. WLFI) while remaining strictly post-only ALO (sell >= ask >= bid, buy <= bid <= ask).
    """
    raw_px = bid if side == "buy" else ask
    if (
        apply_collar
        and max_collar_pct > 0
        and ref_px is not None
        and math.isfinite(ref_px)
        and ref_px > 0
    ):
        collar_frac = max(0.0, float(max_collar_pct) / 100.0)
        if side == "sell":
            raw_px = max(raw_px, float(ref_px) * (1.0 - collar_frac))
        else:
            raw_px = min(raw_px, float(ref_px) * (1.0 + collar_frac))
    return round_hl_price(raw_px, sz_decimals, side=side)


def _orphan_close_px(
    side: str,
    bid: float | None,
    ask: float | None,
    ref_px: float | None,
    sz_decimals: int,
    *,
    max_oracle_slip_pct: float = 2.0,
) -> float | None:
    """Passive (post-only) closing price for a position whose book is one-sided or empty.

    Requires a finite positive ``ref_px`` (oracle) and bounds adverse slippage within
    ``max_oracle_slip_pct`` of the oracle so a rogue Testnet quote on a thin book can never drag
    an unwind order far away from fair value.
    """
    if ref_px is None or not math.isfinite(ref_px) or ref_px <= 0:
        return None
    max_adverse_frac = max(0.0, float(max_oracle_slip_pct) / 100.0)
    tick_frac = 1e-4
    if side == "sell":
        floor_px = ref_px * (1.0 - max_adverse_frac)
        preferred = ref_px
        if ask is not None and math.isfinite(ask) and ask >= floor_px:
            preferred = min(preferred, ask)
        px = round_hl_price(preferred, sz_decimals, side="sell")
        if bid is not None and math.isfinite(bid) and px <= bid:
            px = round_hl_price(bid * (1.0 + tick_frac), sz_decimals, side="sell")
            if px <= bid:
                return None
        if not math.isfinite(px) or px <= 0 or (px < floor_px and (bid is None or px <= bid)):
            return None
        return px
    ceil_px = ref_px * (1.0 + max_adverse_frac)
    preferred = ref_px
    if bid is not None and math.isfinite(bid) and bid <= ceil_px:
        preferred = max(preferred, bid)
    px = round_hl_price(preferred, sz_decimals, side="buy")
    if ask is not None and math.isfinite(ask) and px >= ask:
        px = round_hl_price(ask * (1.0 - tick_frac), sz_decimals, side="buy")
        if px >= ask:
            return None
    if not math.isfinite(px) or px <= 0 or (px > ceil_px and (ask is None or px >= ask)):
        return None
    return px


def _step_order_passive_one_tick(order: PlannedOrder, spec: AssetSpec | None) -> PlannedOrder | None:
    """Return a strictly more passive pure-ALO copy stepped 1 tick away from touch (buy down, sell up)."""
    sz_dec = spec.sz_decimals if spec is not None else 2
    px = float(order.limit_px)
    if not (math.isfinite(px) and px > 0.0):
        return None
    tick = _minimal_hl_tick(px * (1.0 - 1e-9) if order.side == "buy" else px, sz_dec)
    raw_px = (px - tick) if order.side == "buy" else (px + tick)
    if raw_px <= 0.0:
        return None
    try:
        new_px = round_hl_price(raw_px, sz_dec, side=order.side)
    except ValueError:
        return None
    if (order.side == "buy" and new_px >= px) or (order.side == "sell" and new_px <= px):
        return None
    return PlannedOrder(
        coin=order.coin,
        side=order.side,
        limit_px=new_px,
        sz=order.sz,
        notional_usd=round(order.sz * new_px, 2),
        tif="Alo",
        reduce_only=order.reduce_only,
        child_index=order.child_index,
        recommended_pause_sec=order.recommended_pause_sec,
        est_concave_impact_bps=order.est_concave_impact_bps,
    )
