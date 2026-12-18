"""Cross-DEX execution cost helpers: carry half-life, maker support, one-leg slip, exit cost, gross notional."""

from __future__ import annotations

from typing import Any

from hl_quant import cross_dex_scanner as cds
from hl_quant.apps.cross_dex.config import CrossDexPaperConfig
from hl_quant.common.num import as_float, opt_finite_float
from hl_quant.alpha.carry.entry_gates import estimate_carry_half_life_hours as estimate_carry_half_life_hours


def _other_supports_maker_alo(dex: str) -> bool:
    """Return True when the counterparty DEX supports passive post-only ALO maker orders.

    Variational Omni is an OLP RFQ venue (0 bps explicit fee, firm bid/ask quotes);
    fills always cross the RFQ spread and must never be zero-slippage ALO modeled.
    """
    return str(dex or "").strip().lower() != "variational"


def _compute_one_leg_slip_bps(
    bids: Any,
    asks: Any,
    *,
    is_sell: bool,
    clip_usd: float,
) -> float | None:
    """Compute one-way L2/RFQ slippage (bps vs mid) for a single venue leg."""
    if not isinstance(bids, (list, tuple)) or not isinstance(asks, (list, tuple)) or not bids or not asks:
        return None
    b0, a0 = bids[0], asks[0]
    if not isinstance(b0, (list, tuple)) or not isinstance(a0, (list, tuple)) or len(b0) < 2 or len(a0) < 2:
        return None
    bp, ap = opt_finite_float(b0[0]), opt_finite_float(a0[0])
    if bp is None or ap is None or bp <= 0.0 or ap <= 0.0 or bp > ap:
        return None
    mid = 0.5 * (bp + ap)
    levels = bids if is_sell else asks
    vwap, filled = cds.compute_book_vwap(list(levels), clip_usd)
    if vwap is None or filled < clip_usd * 0.98 or mid <= 0.0:
        return None
    raw = ((mid - vwap) / mid * 1e4) if is_sell else ((vwap - mid) / mid * 1e4)
    return round(max(0.0, float(raw)), 4)


def _estimate_exit_cost_usd(
    cfg: CrossDexPaperConfig,
    other_dex: str,
    hl_notional_usd: float,
    other_notional_usd: float,
    pos: dict[str, Any],
) -> float:
    """Exit fees + L2 slip (entry-observed) for unwinding both legs at current notional.

    ``entry_cost_usd`` / ``net_pnl_usd`` only include costs already paid; this estimates the second
    half of the round trip so the liquidation view of an open pair is not overstated.
    """
    use_alo = cfg.use_alo_maker_active
    other_alo = bool(use_alo and cfg.use_other_maker_alo and _other_supports_maker_alo(other_dex))
    raw_slip = as_float(pos.get("entry_l2_slip_bps"), 0.0)
    if other_alo:
        slip_bps = 0.0
    elif use_alo and not _other_supports_maker_alo(other_dex):
        saved_exec_slip = opt_finite_float(pos.get("entry_exec_slip_bps"))
        slip_bps = saved_exec_slip if (saved_exec_slip is not None and saved_exec_slip > 0.0) else raw_slip
    elif use_alo:
        slip_bps = 0.5 * raw_slip
    else:
        slip_bps = raw_slip
    exit_notional = 0.5 * (max(0.0, hl_notional_usd) + max(0.0, other_notional_usd))
    oth_exit_fee = cfg.other_fee_bps(other_dex, is_maker=other_alo)
    return exit_notional * (cfg.eff_hl_fee_bps + oth_exit_fee + slip_bps) * 1e-4


def _pair_gross_notional_usd(pos: dict[str, Any]) -> float:
    hl_n = opt_finite_float(pos.get("hl_notional_usd"))
    oth_n = opt_finite_float(pos.get("other_notional_usd"))
    if hl_n is not None and oth_n is not None:
        return max(0.0, hl_n) + max(0.0, oth_n)
    return 2.0 * max(0.0, as_float(pos.get("leg_notional_usd"), 0.0))


def _split_raw_l2_book(raw_book: Any) -> tuple[Any, Any]:
    if isinstance(raw_book, (tuple, list)) and len(raw_book) == 2:
        return raw_book[0], raw_book[1]
    return [], []
