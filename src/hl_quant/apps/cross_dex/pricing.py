"""Cross-DEX execution cost helpers: carry half-life, maker support, one-leg slip, exit cost, gross notional."""

from __future__ import annotations

import math
import statistics
from typing import Any

from hl_quant import cross_dex_scanner as cds
from hl_quant.apps.cross_dex.config import CrossDexPaperConfig
from hl_quant.common.num import as_float, opt_finite_float


def estimate_carry_half_life_hours(
    samples: list[list[float]] | list[tuple[float, float]] | None,
    *,
    spread_apr: float,
    ewma_apr: float | None = None,
    default_half_life_hours: float = 72.0,
    min_samples: int = 6,
    explicit_half_life_hours: float | None = None,
    entry_apr_pct: float | None = None,
) -> float:
    """Estimate expected carry spread half-life in hours via uncentered zero-origin AR(1) + shelf guard."""
    if explicit_half_life_hours is not None and math.isfinite(float(explicit_half_life_hours)) and float(explicit_half_life_hours) > 0.0:
        return float(explicit_half_life_hours)
    prior = max(1.0, float(default_half_life_hours))
    clean: list[tuple[float, float]] = []
    for item in samples or ():
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            raw_ts, raw_apr = item[0], item[1]
            if raw_ts is None or raw_apr is None or isinstance(raw_ts, bool) or isinstance(raw_apr, bool) or type(raw_ts).__name__ in ("bool", "bool_") or type(raw_apr).__name__ in ("bool", "bool_"):
                continue
            try:
                ts_v, apr_v = float(raw_ts), float(raw_apr)
            except (TypeError, ValueError):
                continue
            if math.isfinite(ts_v) and math.isfinite(apr_v):
                clean.append((ts_v, apr_v))
    if len(clean) < max(2, int(min_samples)):
        if ewma_apr is not None and math.isfinite(float(ewma_apr)) and spread_apr > 1e-6:
            if float(ewma_apr) < 0.75 * spread_apr:
                ratio = max(0.15, min(1.0, max(0.0, float(ewma_apr)) / spread_apr))
                return round(max(4.0, prior * ratio), 3)
        return round(prior, 3)

    clean.sort(key=lambda kv: kv[0])
    dts = [(clean[i][0] - clean[i - 1][0]) / 3_600_000.0 for i in range(1, len(clean)) if clean[i][0] > clean[i - 1][0]]
    dt_h = float(statistics.median(dts)) if dts else 4.0
    dt_h = max(0.25, dt_h)
    vals = [v for _, v in clean]
    mu = sum(vals) / len(vals)
    var = sum((v - mu) ** 2 for v in vals) / len(vals)
    std = math.sqrt(max(0.0, var))
    if var <= 1e-6 or (abs(mu) > 1e-6 and std <= 0.10 * abs(mu) and vals[-1] >= 0.85 * abs(mu)):
        return round(prior, 3)

    y_pos = [max(0.0, v) for v in vals]
    if y_pos[-1] <= 1e-9:
        return round(max(0.5, dt_h), 3)
    num = sum(y_pos[i - 1] * y_pos[i] for i in range(1, len(y_pos)))
    den = sum(y_pos[i - 1] ** 2 for i in range(1, len(y_pos)))
    if den <= 1e-9:
        emp_hl = max(0.5, dt_h)
    else:
        phi = num / den
        if phi >= 0.995:
            emp_hl = min(240.0, max(prior, dt_h * len(vals)))
        elif phi <= 0.0:
            emp_hl = max(0.5, dt_h)
        else:
            emp_hl = max(0.5, min(240.0, -dt_h * math.log(2.0) / math.log(phi)))

    span_h = max(dt_h * len(vals), (clean[-1][0] - clean[0][0]) / 3_600_000.0)
    eff_entry = float(entry_apr_pct) if (entry_apr_pct is not None and float(entry_apr_pct) > 0.0) else 0.0
    if eff_entry > 0.0 and len(vals) >= 12:
        frac_above = sum(1 for v in vals if v >= eff_entry) / float(len(vals))
        if mu >= 1.5 * eff_entry and frac_above >= 0.75 and vals[-1] >= eff_entry:
            emp_hl = max(emp_hl, min(240.0, max(24.0, span_h)))
    return round(max(0.5, min(240.0, emp_hl)), 3)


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
