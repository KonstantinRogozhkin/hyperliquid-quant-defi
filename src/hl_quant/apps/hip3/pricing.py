"""Per-leg pricing helpers: fees, RFQ slippage, oracle caps, carry half-life, pair notional."""

from __future__ import annotations

import math
import statistics
from typing import Any

from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import cross_dex_scanner as cds
from hl_quant.apps.hip3.config import Hip3PaperConfig
from hl_quant.common.num import as_float, opt_finite_float


def _book_half_spread_bps(raw_book: Any) -> float:
    """Extract BBO half-spread (bps) from raw ``(bids, asks)`` L2 book; returns ``0.0`` if unavailable."""
    if not (isinstance(raw_book, (tuple, list)) and len(raw_book) == 2):
        return 0.0
    bids, asks = raw_book[0], raw_book[1]
    if not (isinstance(bids, (list, tuple)) and isinstance(asks, (list, tuple)) and bids and asks):
        return 0.0
    try:
        b0, a0 = bids[0], asks[0]
        bb = float(b0["px"] if isinstance(b0, dict) else b0[0])
        ba = float(a0["px"] if isinstance(a0, dict) else a0[0])
    except (TypeError, ValueError, KeyError, IndexError):
        return 0.0
    if not (math.isfinite(bb) and math.isfinite(ba) and bb > 0.0 and ba > bb):
        return 0.0
    mid = 0.5 * (bb + ba)
    return max(0.0, ((ba - bb) / (2.0 * mid)) * 1e4)


def _is_rfq_venue_market(mkt: hip3.Hip3BuilderMarket | None) -> bool:
    if mkt is None:
        return False
    return str(getattr(mkt, "dex", "") or "").strip().lower() == "variational" or str(
        getattr(mkt, "full_symbol", "") or ""
    ).startswith("variational:")


def _pos_has_rfq_leg(pos: dict[str, Any]) -> bool:
    return (
        str(pos.get("short_symbol") or "").startswith("variational:")
        or str(pos.get("long_symbol") or "").startswith("variational:")
        or str(pos.get("short_dex") or "").strip().lower() == "variational"
        or str(pos.get("long_dex") or "").strip().lower() == "variational"
    )


def _leg_rfq_vwap_slip_bps(raw_book: Any, *, side: str, clip_usd: float) -> float:
    """Measure one-way crossing slip (bps vs book mid) for an OLP RFQ venue like Variational."""
    if not (isinstance(raw_book, (tuple, list)) and len(raw_book) == 2):
        return 4.5
    bids_raw, asks_raw = raw_book[0], raw_book[1]
    if not (isinstance(bids_raw, (list, tuple)) and isinstance(asks_raw, (list, tuple)) and bids_raw and asks_raw):
        return 4.5
    bids: list[tuple[float, float]] = []
    asks: list[tuple[float, float]] = []
    for row in bids_raw:
        try:
            px = float(row["px"] if isinstance(row, dict) else row[0])
            sz = float(row["sz"] if isinstance(row, dict) else row[1])
            if math.isfinite(px) and math.isfinite(sz) and px > 0.0 and sz > 0.0:
                bids.append((px, sz))
        except (TypeError, ValueError, KeyError, IndexError):
            continue
    for row in asks_raw:
        try:
            px = float(row["px"] if isinstance(row, dict) else row[0])
            sz = float(row["sz"] if isinstance(row, dict) else row[1])
            if math.isfinite(px) and math.isfinite(sz) and px > 0.0 and sz > 0.0:
                asks.append((px, sz))
        except (TypeError, ValueError, KeyError, IndexError):
            continue
    if not bids or not asks:
        return 4.5
    bids.sort(key=lambda t: -t[0])
    asks.sort(key=lambda t: t[0])
    bb, ba = bids[0][0], asks[0][0]
    if ba < bb or bb <= 0.0:
        return 4.5
    mid = 0.5 * (bb + ba)
    levels = bids if side == "sell" else asks
    vwap, filled = cds.compute_book_vwap(levels, max(1.0, float(clip_usd)))
    if vwap is not None and filled > 0.0:
        slip = ((mid - vwap) / mid * 1e4) if side == "sell" else ((vwap - mid) / mid * 1e4)
        return round(max(0.0, slip), 4)
    return round(max(0.0, _book_half_spread_bps(raw_book)), 4)


def _is_oracle_median_blocked(
    base_symbol: str,
    med_oracle_div_bps: float,
    cfg: Hip3PaperConfig,
    *,
    effective_cap_bps: float | None = None,
) -> bool:
    cap = float(effective_cap_bps) if effective_cap_bps is not None else float(cfg.max_median_oracle_div_bps)
    if cap <= 0.0:
        return False
    allow = {str(s).strip().upper() for s in cfg.oracle_div_allowlist if str(s).strip()}
    if str(base_symbol or "").strip().upper() in allow:
        return False
    return med_oracle_div_bps > cap


def _effective_hip3_oracle_caps(
    opp: hip3.Hip3CrossBuilderOpp,
    cfg: Hip3PaperConfig,
) -> tuple[float, float]:
    """Resolve effective ``(max_oracle_div_bps, max_median_oracle_div_bps)`` never exceeding 15.0 bps."""
    base_ora = float(cfg.max_oracle_div_bps)
    base_med = float(cfg.max_median_oracle_div_bps)
    is_equity_or_cmdty = str(opp.base_symbol or "").strip().upper() not in hip3.CRYPTO_24X7_BASES
    if (
        cfg.use_alo_maker_active
        and cfg.require_growth_mode
        and is_equity_or_cmdty
        and not opp.oracle_risk_warning
        and float(opp.spread_apr_pct) >= float(cfg.equity_carry_oracle_div_min_apr_pct)
        and float(cfg.equity_carry_oracle_div_cap_bps) > base_ora
    ):
        cap_15 = min(15.0, float(cfg.equity_carry_oracle_div_cap_bps))
        eff_ora = max(base_ora, cap_15)
        eff_med = min(eff_ora, max(base_med, cap_15)) if base_med > 0.0 else base_med
        return eff_ora, eff_med
    return base_ora, base_med


def estimate_carry_half_life_hours(
    samples: list[list[float]] | list[tuple[float, float]] | None,
    *,
    spread_apr: float,
    ewma_apr: float | None = None,
    default_half_life_hours: float = 72.0,
    min_samples: int = 6,
    explicit_half_life_hours: float | None = None,
    shrink_short_samples: bool = False,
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
    clean.sort(key=lambda kv: kv[0])
    vals = [v for _, v in clean]
    dts = [(clean[i][0] - clean[i - 1][0]) / 3_600_000.0 for i in range(1, len(clean)) if clean[i][0] > clean[i - 1][0]]
    dt_h = float(statistics.median(dts)) if dts else 4.0
    dt_h = max(0.25, dt_h)
    span_h = (
        max(dt_h * len(vals), (clean[-1][0] - clean[0][0]) / 3_600_000.0)
        if len(clean) >= 2
        else 0.0
    )
    mu = (sum(vals) / len(vals)) if vals else 0.0
    eff_entry = float(entry_apr_pct) if (entry_apr_pct is not None and float(entry_apr_pct) > 0.0) else 0.0
    shelf_floor_h = 0.0
    if eff_entry > 0.0 and vals and vals[-1] >= eff_entry:
        frac_above = sum(1 for v in vals if v >= eff_entry) / float(len(vals))
        ewma_ok = ewma_apr is None or (math.isfinite(float(ewma_apr)) and float(ewma_apr) >= eff_entry)
        if len(vals) >= 12 and mu >= 1.5 * eff_entry and frac_above >= 0.75:
            shelf_floor_h = min(240.0, max(24.0, 2.0 * span_h))
        elif len(vals) >= 6 and span_h >= 6.0 and ewma_ok and mu >= 1.25 * eff_entry and frac_above >= 0.75:
            shelf_floor_h = min(240.0, max(18.0, 2.0 * span_h))

    if len(clean) < max(2, int(min_samples)):
        if shelf_floor_h > 0.0:
            return round(max(prior, shelf_floor_h), 3)
        if ewma_apr is not None and math.isfinite(float(ewma_apr)) and spread_apr > 1e-6:
            if float(ewma_apr) < 0.75 * spread_apr:
                ratio = max(0.15, min(1.0, max(0.0, float(ewma_apr)) / spread_apr))
                return round(max(4.0, prior * ratio), 3)
        return round(prior, 3)

    var = sum((v - mu) ** 2 for v in vals) / len(vals)
    std = math.sqrt(max(0.0, var))
    if var <= 1e-6 or (abs(mu) > 1e-6 and std <= 0.10 * abs(mu) and vals[-1] >= 0.85 * abs(mu)):
        return round(max(prior, shelf_floor_h), 3)

    y_pos = [max(0.0, v) for v in vals]
    if y_pos[-1] <= 1e-9:
        emp_hl = max(0.5, dt_h)
    else:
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

    if shrink_short_samples and len(vals) < 24:
        # Reduce finite-sample Kendall negative bias in short AR(1) windows by shrinking smoothly toward prior.
        w_emp = max(0.0, min(1.0, len(vals) / 24.0))
        emp_hl = w_emp * emp_hl + (1.0 - w_emp) * prior
    if shelf_floor_h > 0.0:
        emp_hl = max(emp_hl, shelf_floor_h)
    return round(max(0.5, min(240.0, emp_hl)), 3)


def _leg_fee_bps(mkt: hip3.Hip3BuilderMarket, *, use_taker: bool) -> float:
    if use_taker:
        if mkt.growth_mode and mkt.est_taker_fee_bps == 4.5 and mkt.deployer_fee_scale == 1.0:
            return 0.90
        return float(mkt.est_taker_fee_bps)
    if mkt.growth_mode and mkt.est_maker_fee_bps == 1.5 and mkt.deployer_fee_scale == 1.0:
        return 0.30
    return float(mkt.est_maker_fee_bps)


def _pair_gross_notional_usd(pos: dict[str, Any]) -> float:
    s_n = opt_finite_float(pos.get("short_notional_usd"))
    l_n = opt_finite_float(pos.get("long_notional_usd"))
    if s_n is not None and l_n is not None:
        return max(0.0, s_n) + max(0.0, l_n)
    return 2.0 * max(0.0, as_float(pos.get("leg_notional_usd"), 0.0))


def _split_raw_l2_book(raw_book: Any) -> tuple[Any, Any]:
    if isinstance(raw_book, (tuple, list)) and len(raw_book) == 2:
        return raw_book[0], raw_book[1]
    return [], []
