"""Per-venue 4h intraday margin, liquidation, and exact-token-quantity accounting."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Mapping

from hl_quant.apps.nmr_hedge.config import VenueRiskSpec


def round_qty_step(qty: float, step: float, min_qty: float) -> float:
    """Floor a non-negative token quantity to the venue lot step (0 when below min_qty)."""
    if qty <= 0.0 or step <= 0.0 or not math.isfinite(qty):
        return 0.0
    rounded = math.floor((qty + 1e-12) / step) * step
    # Avoid floating-point artifacts like 84.10000000000001
    decimals = max(0, -int(math.floor(math.log10(step)))) if step < 1.0 else 0
    rounded = round(rounded, decimals)
    if rounded + 1e-12 < min_qty:
        return 0.0
    return rounded


def estimate_short_liquidation_price(
    venue_equity_usd: float,
    short_qty: float,
    mark_px: float,
    mmr: float,
) -> float | None:
    """Approximate single-asset short liquidation price for an isolated/UTA venue account.

    At liquidation price ``P_liq``:
        ``equity + q * (mark_px - P_liq) == q * P_liq * mmr``
        ``=> P_liq = (equity + q * mark_px) / (q * (1 + mmr))``
    """
    if short_qty <= 0.0 or mark_px <= 0.0 or venue_equity_usd <= 0.0:
        return None
    return (venue_equity_usd + short_qty * mark_px) / (short_qty * (1.0 + mmr))


def max_safe_short_qty(
    venue_equity_usd: float,
    mark_px: float,
    mmr: float,
    headroom_mult: float,
    qty_step: float,
    min_qty: float,
) -> float:
    """Maximum short token quantity such that ``P_liq >= headroom_mult * mark_px``."""
    if venue_equity_usd <= 0.0 or mark_px <= 0.0 or headroom_mult <= 1.0:
        return 0.0
    denom = mark_px * ((headroom_mult - 1.0) + headroom_mult * mmr)
    if denom <= 0.0:
        return 0.0
    return round_qty_step(venue_equity_usd / denom, qty_step, min_qty)


@dataclass
class VenueAccountState:
    """Mutable state of a single venue margin account (Bybit UTA or Hyperliquid)."""

    venue: str
    equity_usd: float
    positions_qty: dict[str, float] = field(default_factory=dict)  # signed: < 0 for short
    liquidated_bars: int = 0
    deleverage_events: int = 0
    min_equity_usd: float = 0.0
    max_mmr_util_pct: float = 0.0
    min_headroom_usd: float = 0.0
    total_fees_usd: float = 0.0
    total_funding_usd: float = 0.0
    total_price_pnl_usd: float = 0.0
    total_earn_usd: float = 0.0
    total_turnover_usd: float = 0.0

    def __post_init__(self) -> None:
        if self.min_equity_usd == 0.0:
            self.min_equity_usd = self.equity_usd
        if self.min_headroom_usd == 0.0:
            self.min_headroom_usd = self.equity_usd

    def active_notional(self, prices: Mapping[str, float]) -> float:
        return sum(abs(q) * float(prices.get(c, 0.0)) for c, q in self.positions_qty.items() if q != 0.0)

    def to_summary(self) -> dict[str, float | int | str]:
        return {
            "venue": self.venue,
            "final_equity_usd": round(self.equity_usd, 2),
            "min_equity_usd": round(self.min_equity_usd, 2),
            "max_mmr_util_pct": round(self.max_mmr_util_pct, 2),
            "min_headroom_usd": round(self.min_headroom_usd, 2),
            "liquidated_bars": int(self.liquidated_bars),
            "deleverage_events": int(self.deleverage_events),
            "total_price_pnl_usd": round(self.total_price_pnl_usd, 2),
            "total_funding_usd": round(self.total_funding_usd, 2),
            "total_fees_usd": round(self.total_fees_usd, 2),
            "total_earn_usd": round(self.total_earn_usd, 2),
            "total_turnover_usd": round(self.total_turnover_usd, 2),
        }


@dataclass(frozen=True)
class BarStepResult:
    """Accounting breakdown of one 4h bar on a single venue account."""

    price_pnl_usd: float
    funding_pnl_usd: float
    fee_usd: float
    earn_usd: float
    bar_mmr_util_pct: float
    liquidated: bool
    deleveraged: bool


def mark_venue_bar_4h(
    account: VenueAccountState,
    prev_close: Mapping[str, float],
    bar_high: Mapping[str, float],
    bar_low: Mapping[str, float],
    bar_close: Mapping[str, float],
    bar_funding: Mapping[str, float],
    risk_specs: Mapping[str, VenueRiskSpec],
    *,
    fee_rt_bps: float,
    max_mmr_util: float,
    free_cash_earn_apr: float = 0.0,
    dt_years: float = 4.0 / (365.0 * 24.0),
    min_equity_floor_usd: float = 0.0,
    conservative_intrabar_funding: bool = False,
) -> BarStepResult:
    """Apply funding settlement, intrabar risk checks, and close MTM before rebalancing."""
    one_way_fee = max(0.0, fee_rt_bps) * 0.5 * 1e-4
    liquidated = False
    deleveraged = False
    bar_mmr_util_pct = 0.0
    realized_delev_pnl = 0.0
    fee_usd = 0.0

    # --- Step 0: Settle boundary funding on held q_{t-1} at prev_close BEFORE intrabar risk checks ---
    fn_pnl = 0.0
    deferred_fn_pnl = 0.0
    held_coins = [c for c, q in account.positions_qty.items() if abs(q) > 0.0 and c in risk_specs]
    for c in held_coins:
        q = account.positions_qty[c]
        p_prev = float(prev_close.get(c, 0.0))
        if p_prev > 0.0:
            # Positive funding rate pays shorts (q < 0) and charges longs (q > 0).
            cf = (-q) * p_prev * float(bar_funding.get(c, 0.0))
            if conservative_intrabar_funding and cf > 0.0:
                # Defer positive intrabar funding credits until after Step A risk checks.
                deferred_fn_pnl += cf
            else:
                fn_pnl += cf
    if fn_pnl != 0.0:
        account.equity_usd = max(0.0, account.equity_usd + fn_pnl)
        account.total_funding_usd += fn_pnl
        account.min_equity_usd = min(account.min_equity_usd, account.equity_usd)

    # --- Step A: Intraday worst-case adverse liquidation / equity-floor / MMR deleverage check ---
    if held_coins:
        adverse_upnl = 0.0
        adverse_mmr = 0.0
        for c in held_coins:
            q = account.positions_qty[c]
            p_prev = float(prev_close.get(c, 0.0))
            p_adv = float(bar_high.get(c, p_prev)) if q < 0.0 else float(bar_low.get(c, p_prev))
            if p_prev <= 0.0 or p_adv <= 0.0:
                continue
            adverse_upnl += q * (p_adv - p_prev)
            adverse_mmr += abs(q) * p_adv * risk_specs[c].mmr

        intraday_eq = account.equity_usd + adverse_upnl
        headroom = intraday_eq - adverse_mmr
        account.min_headroom_usd = min(account.min_headroom_usd, headroom)
        if adverse_mmr > 0.0:
            util = (adverse_mmr / intraday_eq) if intraday_eq > 0.0 else 10.0
            bar_mmr_util_pct = util * 100.0
            account.max_mmr_util_pct = max(account.max_mmr_util_pct, bar_mmr_util_pct)
            if min_equity_floor_usd > 0.0 and intraday_eq <= min_equity_floor_usd:
                # Only treat as a floor stop if the fill stays within observed [low, high] and equity > stop MMR.
                loss_limit = max(0.0, account.equity_usd - min_equity_floor_usd)
                stop_frac = max(0.0, min(1.0, loss_limit / max(1e-12, -adverse_upnl))) if adverse_upnl < 0.0 else 0.0
                stop_mmr = 0.0
                stop_fee = 0.0
                stop_turnover = 0.0
                stop_pnl = 0.0
                for c in held_coins:
                    q = account.positions_qty[c]
                    p_prev = float(prev_close.get(c, 0.0))
                    p_hi = float(bar_high.get(c, p_prev))
                    p_lo = float(bar_low.get(c, p_prev))
                    p_adv = p_hi if q < 0.0 else p_lo
                    p_stop_raw = p_prev + stop_frac * (p_adv - p_prev)
                    # Clamp to observed candle range so gaps through the stop fill at worst feasible candle bound.
                    p_stop = max(p_lo, min(p_hi, p_stop_raw))
                    stop_pnl += q * (p_stop - p_prev)
                    stop_mmr += abs(q) * p_stop * risk_specs[c].mmr
                    stop_fee += abs(q) * p_stop * one_way_fee
                    stop_turnover += abs(q) * p_stop
                stop_eq = account.equity_usd + stop_pnl
                if stop_eq > stop_mmr:
                    deleveraged = True
                    account.deleverage_events += 1
                    account.total_turnover_usd += stop_turnover
                    realized_delev_pnl = stop_pnl
                    fee_usd += stop_fee
                    account.total_price_pnl_usd += realized_delev_pnl
                    account.total_fees_usd += stop_fee
                    account.equity_usd = max(0.0, stop_eq - stop_fee)
                    account.min_equity_usd = min(account.min_equity_usd, account.equity_usd)
                    account.positions_qty = {c: 0.0 for c in account.positions_qty}
                    return BarStepResult(
                        price_pnl_usd=realized_delev_pnl,
                        funding_pnl_usd=fn_pnl,
                        fee_usd=fee_usd,
                        earn_usd=0.0,
                        bar_mmr_util_pct=bar_mmr_util_pct,
                        liquidated=False,
                        deleveraged=True,
                    )
            if intraday_eq <= adverse_mmr:
                # Venue liquidates all positions at the adverse barrier.
                liquidated = True
                account.liquidated_bars += 1
                liq_fee = sum(
                    abs(account.positions_qty[c])
                    * (float(bar_high.get(c, prev_close.get(c, 0.0))) if account.positions_qty[c] < 0 else float(bar_low.get(c, prev_close.get(c, 0.0))))
                    * one_way_fee
                    for c in held_coins
                )
                fee_usd += liq_fee
                realized_delev_pnl = adverse_upnl
                account.total_price_pnl_usd += adverse_upnl
                account.total_fees_usd += liq_fee
                account.equity_usd = max(0.0, intraday_eq - liq_fee - adverse_mmr * 0.5)
                account.min_equity_usd = min(account.min_equity_usd, account.equity_usd)
                account.positions_qty = {c: 0.0 for c in account.positions_qty}
                return BarStepResult(
                    price_pnl_usd=realized_delev_pnl,
                    funding_pnl_usd=fn_pnl,
                    fee_usd=fee_usd,
                    earn_usd=0.0,
                    bar_mmr_util_pct=bar_mmr_util_pct,
                    liquidated=True,
                    deleveraged=False,
                )
            if util > max_mmr_util:
                # Safety deleverage before hitting liquidation barrier.
                deleveraged = True
                account.deleverage_events += 1
                keep_ratio = max(0.0, min(1.0, (max_mmr_util * 0.70) / util))
                cut_ratio = 1.0 - keep_ratio
                for c in held_coins:
                    q = account.positions_qty[c]
                    p_prev = float(prev_close.get(c, 0.0))
                    p_adv = float(bar_high.get(c, p_prev)) if q < 0.0 else float(bar_low.get(c, p_prev))
                    cut_q = q * cut_ratio
                    pnl_cut = cut_q * (p_adv - p_prev)
                    fee_cut = abs(cut_q) * p_adv * one_way_fee
                    realized_delev_pnl += pnl_cut
                    fee_usd += fee_cut
                    account.total_turnover_usd += abs(cut_q) * p_adv
                    account.positions_qty[c] = q * keep_ratio
                account.equity_usd = max(0.0, account.equity_usd + realized_delev_pnl - fee_usd)

    # --- Step B: Bar-close MTM (exact token qty) and strictly unencumbered cash yield ---
    px_pnl = 0.0
    active_notional = 0.0
    for c, q in list(account.positions_qty.items()):
        if abs(q) == 0.0:
            continue
        p_prev = float(prev_close.get(c, 0.0))
        p_cur = float(bar_close.get(c, p_prev))
        if p_prev <= 0.0 or p_cur <= 0.0:
            continue
        px_pnl += q * (p_cur - p_prev)
        active_notional += abs(q) * p_cur

    # Strictly unencumbered cash only: NEVER double-count yield on margin backing active shorts.
    free_cash = max(0.0, account.equity_usd - active_notional)
    earn_usd = free_cash * free_cash_earn_apr * dt_years if free_cash_earn_apr > 0.0 else 0.0

    # Credit deferred positive intrabar funding ONLY if the position survived Step A without deleveraging.
    post_fn_pnl = deferred_fn_pnl if (not deleveraged and deferred_fn_pnl > 0.0) else 0.0
    if post_fn_pnl > 0.0:
        account.total_funding_usd += post_fn_pnl

    account.equity_usd = max(0.0, account.equity_usd + px_pnl + earn_usd + post_fn_pnl)
    account.total_price_pnl_usd += realized_delev_pnl + px_pnl
    account.total_earn_usd += earn_usd
    account.total_fees_usd += fee_usd
    account.min_equity_usd = min(account.min_equity_usd, account.equity_usd)

    return BarStepResult(
        price_pnl_usd=realized_delev_pnl + px_pnl,
        funding_pnl_usd=fn_pnl + post_fn_pnl,
        fee_usd=fee_usd,
        earn_usd=earn_usd,
        bar_mmr_util_pct=bar_mmr_util_pct,
        liquidated=liquidated,
        deleveraged=deleveraged,
    )


def rebalance_venue_bar_4h(
    account: VenueAccountState,
    bar_close: Mapping[str, float],
    target_qty: Mapping[str, float],
    risk_specs: Mapping[str, VenueRiskSpec],
    *,
    fee_rt_bps: float,
    rebalance_band_qty: Mapping[str, float] | None = None,
    rebalance_band_notional_usd: Mapping[str, float] | None = None,
    skip_rebalance: bool = False,
) -> float:
    """Execute end-of-bar target rebalance (deadband + lot step + one-way taker fee)."""
    if skip_rebalance:
        return 0.0
    one_way_fee = max(0.0, fee_rt_bps) * 0.5 * 1e-4
    bands = rebalance_band_qty or {}
    usd_bands = rebalance_band_notional_usd or {}
    # Stage proposed targets so we can enforce aggregate initial margin before committing increases.
    staged: dict[str, float] = {c: float(account.positions_qty.get(c, 0.0)) for c in risk_specs}
    staged_fees: dict[str, float] = {}
    staged_turnover: dict[str, float] = {}
    for c, spec in risk_specs.items():
        if account.equity_usd <= 0.0:
            staged[c] = 0.0
            continue
        p_cur = float(bar_close.get(c, 0.0))
        if p_cur <= 0.0 or not math.isfinite(p_cur):
            continue
        cur_q = float(account.positions_qty.get(c, 0.0))
        raw_tgt = float(target_qty.get(c, 0.0))
        sign = -1.0 if raw_tgt < 0.0 else (1.0 if raw_tgt > 0.0 else 0.0)
        tgt_q = sign * round_qty_step(abs(raw_tgt), spec.qty_step, spec.min_qty)
        band = float(bands.get(c, 0.0))
        usd_band = float(usd_bands.get(c, 0.0))
        # Always honor fresh entries (cur_q == 0) and explicit flattens (tgt_q == 0); apply deadband only when adjusting.
        if cur_q != 0.0 and tgt_q != 0.0:
            if abs(tgt_q - cur_q) + 1e-12 < band:
                continue
            if usd_band > 0.0 and abs(tgt_q - cur_q) * p_cur + 1e-12 < usd_band:
                continue
        delta_q = tgt_q - cur_q
        if abs(delta_q) <= 1e-12:
            continue
        # Enforce IMR on any exposure increase: reject increase if post-fee equity cannot cover aggregate IMR.
        if abs(tgt_q) > abs(cur_q) + 1e-12:
            other_imr = sum(
                abs(staged[k]) * float(bar_close.get(k, 0.0)) * risk_specs[k].imr
                for k in risk_specs
                if k != c and float(bar_close.get(k, 0.0)) > 0.0
            )
            tentative_fee = sum(staged_fees.values()) + abs(delta_q) * p_cur * one_way_fee
            required_imr = other_imr + abs(tgt_q) * p_cur * spec.imr
            if required_imr > max(0.0, account.equity_usd - tentative_fee):
                continue
        notional_chg = abs(delta_q) * p_cur
        staged[c] = tgt_q
        staged_fees[c] = notional_chg * one_way_fee
        staged_turnover[c] = notional_chg

    rebal_fee = sum(staged_fees.values())
    for c, q_new in staged.items():
        account.positions_qty[c] = q_new
    account.total_turnover_usd += sum(staged_turnover.values())

    if rebal_fee > 0.0:
        account.equity_usd = max(0.0, account.equity_usd - rebal_fee)
        account.total_fees_usd += rebal_fee
        account.min_equity_usd = min(account.min_equity_usd, account.equity_usd)
    return rebal_fee


def step_venue_bar_4h(
    account: VenueAccountState,
    prev_close: Mapping[str, float],
    bar_high: Mapping[str, float],
    bar_low: Mapping[str, float],
    bar_close: Mapping[str, float],
    bar_funding: Mapping[str, float],
    target_qty: Mapping[str, float],
    risk_specs: Mapping[str, VenueRiskSpec],
    *,
    fee_rt_bps: float,
    max_mmr_util: float,
    free_cash_earn_apr: float = 0.0,
    dt_years: float = 4.0 / (365.0 * 24.0),
    rebalance_band_qty: Mapping[str, float] | None = None,
    rebalance_band_notional_usd: Mapping[str, float] | None = None,
    min_equity_floor_usd: float = 0.0,
) -> BarStepResult:
    """Advance one venue margin account across a 4h OHLC bar (mark -> optional rebalance)."""
    mark = mark_venue_bar_4h(
        account,
        prev_close,
        bar_high,
        bar_low,
        bar_close,
        bar_funding,
        risk_specs,
        fee_rt_bps=fee_rt_bps,
        max_mmr_util=max_mmr_util,
        free_cash_earn_apr=free_cash_earn_apr,
        dt_years=dt_years,
        min_equity_floor_usd=min_equity_floor_usd,
    )
    rebal_fee = rebalance_venue_bar_4h(
        account,
        bar_close,
        target_qty,
        risk_specs,
        fee_rt_bps=fee_rt_bps,
        rebalance_band_qty=rebalance_band_qty,
        rebalance_band_notional_usd=rebalance_band_notional_usd,
        skip_rebalance=(mark.liquidated or mark.deleveraged),
    )
    if rebal_fee <= 0.0:
        return mark
    return BarStepResult(
        price_pnl_usd=mark.price_pnl_usd,
        funding_pnl_usd=mark.funding_pnl_usd,
        fee_usd=mark.fee_usd + rebal_fee,
        earn_usd=mark.earn_usd,
        bar_mmr_util_pct=mark.bar_mmr_util_pct,
        liquidated=mark.liquidated,
        deleveraged=mark.deleveraged,
    )
