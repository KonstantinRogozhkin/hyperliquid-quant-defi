"""Passive ALO execution quote of a single leg (used by the carry and stat-arb sleeves and the executor)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
from typing import Any

import numpy as np

from hl_quant.alpha.mm.quoting import ASParams, L2BookSnapshot, _hl_price_tick, compute_as_quotes
from hl_quant.domain.instruments import HIP3_GROWTH_MAKER_FEE_BPS
from hl_quant.hl_lob_tkan import RollingAlphaDecayMonitor, TemporalKANSplineForecaster
from hl_quant.risk.precision import round_hl_price, round_hl_size
from hl_quant.risk.violations import AssetSpec


@dataclass(frozen=True, slots=True)
class PassiveLegExecutionQuote:
    """Single-leg Post-Only Maker (``ALO``) quote produced by the A-S + T-KAN passive execution layer."""

    coin: str
    side: str  # "buy" or "sell"
    limit_px: float
    sz: float
    notional_usd: float
    tif: str
    reduce_only: bool
    mid_px: float
    fair_px: float
    reservation_px: float
    best_bid: float
    best_ask: float
    half_spread_bps: float
    tkan_tilt_bps: float
    maker_fee_bps: float
    fill_prob_est: float
    expected_spread_capture_bps: float
    expected_edge_bps: float
    expected_net_edge_bps: float
    effective_cost_bps: float
    post_only_safe: bool
    used_fallback: bool
    used_l2_fallback: bool
    fallback_reason: str | None = None
    halt_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _infer_passive_sz_decimals(mid_px: float) -> int:
    if mid_px >= 10_000.0:
        return 5
    if mid_px >= 500.0:
        return 4
    if mid_px >= 20.0:
        return 2
    if mid_px >= 1.0:
        return 1
    return 0


def _paper_sz_decimals(mid_px: float) -> int:
    """``szDecimals`` for paper quotes: a price may carry ``6 - szDecimals`` decimals.

    From $100 up the five-significant-figure rule binds first and four size decimals do no harm. Below that they
    would round a quote to a whole cent: 20 bps on a $5 coin, and no bid at all under $0.01.
    """
    return 4 if mid_px >= 100.0 else _infer_passive_sz_decimals(mid_px)


def _is_valid_l2_snapshot(s: L2BookSnapshot) -> bool:
    return (
        math.isfinite(s.best_bid)
        and math.isfinite(s.best_ask)
        and math.isfinite(s.mid_px)
        and math.isfinite(s.microprice)
        and math.isfinite(s.bid_sz1)
        and math.isfinite(s.ask_sz1)
        and math.isfinite(s.imbalance5)
        and math.isfinite(s.book_spread_bps)
        and s.best_bid > 0.0
        and s.best_ask >= s.best_bid
        and s.mid_px > 0.0
        and s.microprice > 0.0
        and s.bid_sz1 >= 0.0
        and s.ask_sz1 >= 0.0
        and s.book_spread_bps >= 0.0
    )


def _parse_book_num(val: object) -> tuple[bool, float | None]:
    if val is None or isinstance(val, bool) or type(val).__name__ in ("bool", "bool_"):
        return False, None
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False, None
    return True, x


def _safe_pos_finite_float(val: object) -> float | None:
    ok, x = _parse_book_num(val)
    if not ok or x is None or not math.isfinite(x) or x <= 0.0:
        return None
    return x


def compute_passive_execution_quote(
    coin: str,
    side: str,
    *,
    book: L2BookSnapshot | None = None,
    l2_book: tuple[list[tuple[float, float]], list[tuple[float, float]]] | L2BookSnapshot | None = None,
    best_bid: float | None = None,
    best_ask: float | None = None,
    mid_px: float | None = None,
    reference_px: float | None = None,
    spec: AssetSpec | None = None,
    sz_decimals: int | None = None,
    notional_usd: float = 0.0,
    sz: float | None = None,
    inventory_sz: float = 0.0,
    inventory_usd: float = 0.0,
    max_inventory_usd: float = 10_000.0,
    sigma_tau_bps: float = 10.0,
    urgency: float = 0.5,
    horizon_sec: float = 30.0,
    arrival_a_per_sec: float = 0.25,
    kappa_per_bp: float | None = None,
    tkan_tilt_bps: float = 0.0,
    tkan_forecaster: TemporalKANSplineForecaster | None = None,
    alpha_decay_monitor: RollingAlphaDecayMonitor | None = None,
    tkan_feature_row: np.ndarray | list[float] | tuple[float, ...] | None = None,
    growth_mode: bool | None = None,
    maker_fee_bps: float | None = None,
    reduce_only: bool = False,
    params: ASParams | None = None,
    now_ms: int | None = None,
) -> PassiveLegExecutionQuote:
    """Compute a single-leg Post-Only Maker (``ALO``) execution quote via A-S + T-KAN.

    Accepts any of three market-data inputs:
    1. ``book`` (``L2BookSnapshot``) or ``l2_book`` (``(bids_desc, asks_asc)`` or ``L2BookSnapshot``),
    2. ``best_bid`` & ``best_ask`` BBO tuple,
    3. ``mid_px`` / ``reference_px`` fallback (sets ``used_fallback=True``).
    """
    s_norm = str(side or "").strip().lower()
    if s_norm in {"buy", "long", "b"}:
        norm_side = "buy"
    elif s_norm in {"sell", "short", "s"}:
        norm_side = "sell"
    else:
        raise ValueError(f"Unsupported side {side!r}; expected 'buy'/'long' or 'sell'/'short'")

    notional_val = float(notional_usd)
    if not math.isfinite(notional_val):
        raise ValueError(f"notional_usd must be finite, got {notional_usd!r}")
    sz_val: float | None = None
    if sz is not None:
        sz_val = float(sz)
        if not math.isfinite(sz_val):
            raise ValueError(f"sz must be finite, got {sz!r}")
    if maker_fee_bps is not None and not math.isfinite(float(maker_fee_bps)):
        raise ValueError(f"maker_fee_bps must be finite, got {maker_fee_bps!r}")
    sigma_val = float(sigma_tau_bps)
    if not math.isfinite(sigma_val):
        raise ValueError(f"sigma_tau_bps must be finite, got {sigma_tau_bps!r}")
    horizon_val = float(horizon_sec)
    if not math.isfinite(horizon_val):
        raise ValueError(f"horizon_sec must be finite, got {horizon_sec!r}")
    arrival_val = float(arrival_a_per_sec)
    if not math.isfinite(arrival_val):
        raise ValueError(f"arrival_a_per_sec must be finite, got {arrival_a_per_sec!r}")
    inv_sz_val = float(inventory_sz)
    if not math.isfinite(inv_sz_val):
        raise ValueError(f"inventory_sz must be finite, got {inventory_sz!r}")
    inv_usd_val = float(inventory_usd)
    if not math.isfinite(inv_usd_val):
        raise ValueError(f"inventory_usd must be finite, got {inventory_usd!r}")
    max_inv_val = float(max_inventory_usd)
    if not math.isfinite(max_inv_val):
        raise ValueError(f"max_inventory_usd must be finite, got {max_inventory_usd!r}")
    urgency_val = float(urgency)
    if not math.isfinite(urgency_val):
        raise ValueError(f"urgency must be finite, got {urgency!r}")

    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    used_fallback = False
    fallback_reason: str | None = None
    snap: L2BookSnapshot | None = None
    crossed_bbo: tuple[float, float, float] | None = None
    invalid_book: tuple[float | None, float | None] | None = None

    if isinstance(book, L2BookSnapshot):
        if not _is_valid_l2_snapshot(book):
            raise ValueError(f"Invalid L2BookSnapshot for {coin!r}")
        snap = book
    elif isinstance(l2_book, L2BookSnapshot):
        if not _is_valid_l2_snapshot(l2_book):
            raise ValueError(f"Invalid L2BookSnapshot for {coin!r}")
        snap = l2_book
    elif l2_book is not None:
        if not isinstance(l2_book, (tuple, list)) or len(l2_book) != 2:
            invalid_book = (None, None)
        else:
            raw_b_side, raw_a_side = l2_book[0], l2_book[1]
            if (raw_b_side is not None and not isinstance(raw_b_side, (list, tuple))) or (
                raw_a_side is not None and not isinstance(raw_a_side, (list, tuple))
            ):
                invalid_book = (None, None)
            else:
                raw_bids = raw_b_side or []
                raw_asks = raw_a_side or []
                has_raw_l2 = bool(raw_bids) or bool(raw_asks)
                bids_lv: list[tuple[float, float]] = []
                raw_bb: float | None = None
                tob_bid_invalid = False
                for idx, lvl in enumerate(raw_bids[:5]):
                    if not isinstance(lvl, (tuple, list)) or len(lvl) != 2:
                        tob_bid_invalid = True
                        break
                    ok_p, p_f = _parse_book_num(lvl[0])
                    ok_q, q_f = _parse_book_num(lvl[1])
                    if not ok_p or not ok_q or p_f is None or q_f is None:
                        tob_bid_invalid = True
                        break
                    if idx == 0:
                        raw_bb = p_f
                        if not math.isfinite(p_f) or p_f <= 0.0:
                            tob_bid_invalid = True
                    if math.isfinite(p_f) and p_f > 0.0:
                        bids_lv.append((p_f, q_f if (math.isfinite(q_f) and q_f > 0.0) else 0.0))
                asks_lv: list[tuple[float, float]] = []
                raw_ba: float | None = None
                tob_ask_invalid = False
                for idx, lvl in enumerate(raw_asks[:5]):
                    if not isinstance(lvl, (tuple, list)) or len(lvl) != 2:
                        tob_ask_invalid = True
                        break
                    ok_p, p_f = _parse_book_num(lvl[0])
                    ok_q, q_f = _parse_book_num(lvl[1])
                    if not ok_p or not ok_q or p_f is None or q_f is None:
                        tob_ask_invalid = True
                        break
                    if idx == 0:
                        raw_ba = p_f
                        if not math.isfinite(p_f) or p_f <= 0.0:
                            tob_ask_invalid = True
                    if math.isfinite(p_f) and p_f > 0.0:
                        asks_lv.append((p_f, q_f if (math.isfinite(q_f) and q_f > 0.0) else 0.0))
                if bids_lv and asks_lv and not tob_bid_invalid and not tob_ask_invalid:
                    bb = bids_lv[0][0]
                    ba = asks_lv[0][0]
                    m_px = 0.5 * bb + 0.5 * ba
                    if math.isfinite(bb) and math.isfinite(ba) and math.isfinite(m_px) and bb > 0.0 and ba > 0.0 and bb > ba and m_px > 0.0:
                        crossed_bbo = (bb, ba, m_px)
                    elif math.isfinite(bb) and math.isfinite(ba) and math.isfinite(m_px) and bb > 0.0 and ba >= bb and m_px > 0.0:
                        b_sz1, a_sz1 = bids_lv[0][1], asks_lv[0][1]
                        tot1 = b_sz1 + a_sz1
                        micro = (bb * a_sz1 + ba * b_sz1) / tot1 if (tot1 > 0.0 and math.isfinite(tot1)) else m_px
                        if not math.isfinite(micro) or micro <= 0.0:
                            micro = m_px
                        b_usd5 = sum(p * q for p, q in bids_lv)
                        a_usd5 = sum(p * q for p, q in asks_lv)
                        tot5 = b_usd5 + a_usd5
                        imb5 = (b_usd5 - a_usd5) / tot5 if (tot5 > 0.0 and math.isfinite(tot5)) else 0.0
                        if not math.isfinite(imb5):
                            imb5 = 0.0
                        spread_bps = (ba - bb) / m_px * 1e4
                        if math.isfinite(spread_bps) and spread_bps >= 0.0:
                            snap = L2BookSnapshot(
                                coin=coin,
                                observed_ms=ts_ms,
                                best_bid=bb,
                                best_ask=ba,
                                bid_sz1=b_sz1,
                                ask_sz1=a_sz1,
                                imbalance5=imb5,
                                mid_px=m_px,
                                microprice=micro,
                                book_spread_bps=spread_bps,
                            )
                        else:
                            invalid_book = (raw_bb, raw_ba)
                    else:
                        invalid_book = (raw_bb, raw_ba)
                elif has_raw_l2 or tob_bid_invalid or tob_ask_invalid:
                    invalid_book = (raw_bb, raw_ba)

    if snap is None and crossed_bbo is None and invalid_book is None and (best_bid is not None or best_ask is not None):
        ok_b, bb_parsed = _parse_book_num(best_bid)
        ok_a, ba_parsed = _parse_book_num(best_ask)
        if best_bid is None or best_ask is None or not ok_b or not ok_a or bb_parsed is None or ba_parsed is None:
            invalid_book = (bb_parsed if ok_b else None, ba_parsed if ok_a else None)
        else:
            bb = bb_parsed
            ba = ba_parsed
            if bb == 0.0 and ba == 0.0:
                # Absent BBO sentinel (0.0, 0.0) falls through to mid_px_fallback_no_l2
                pass
            elif math.isfinite(bb) and math.isfinite(ba) and bb > 0.0 and ba > 0.0:
                m_px = 0.5 * bb + 0.5 * ba
                if bb > ba and math.isfinite(m_px) and m_px > 0.0:
                    crossed_bbo = (bb, ba, m_px)
                elif ba >= bb and math.isfinite(m_px) and m_px > 0.0:
                    snap = L2BookSnapshot(
                        coin=coin,
                        observed_ms=ts_ms,
                        best_bid=bb,
                        best_ask=ba,
                        bid_sz1=1.0,
                        ask_sz1=1.0,
                        imbalance5=0.0,
                        mid_px=m_px,
                        microprice=m_px,
                        book_spread_bps=(ba - bb) / m_px * 1e4,
                    )
                    used_fallback = True
                    fallback_reason = "bbo_only_no_l2_depth"
                else:
                    invalid_book = (bb, ba)
            else:
                invalid_book = (bb, ba)

    is_gm = (
        bool(growth_mode)
        if growth_mode is not None
        else (
            bool(params.hip3_growth_mode)
            if params is not None
            else (bool(spec.growth_mode) if spec is not None else False)
        )
    )
    if maker_fee_bps is not None:
        eff_fee = float(maker_fee_bps)
    elif params is not None:
        eff_fee = HIP3_GROWTH_MAKER_FEE_BPS if is_gm else float(params.maker_fee_bps)
    else:
        eff_fee = HIP3_GROWTH_MAKER_FEE_BPS if is_gm else 1.5
    if not math.isfinite(eff_fee):
        raise ValueError(f"maker_fee_bps must be finite, got {eff_fee!r}")

    explicit_sz_dec = (
        spec.sz_decimals
        if spec is not None
        else (int(sz_decimals) if sz_decimals is not None else None)
    )

    if crossed_bbo is not None:
        c_bb, c_ba, c_mid = crossed_bbo
        limit_px = c_mid
        if explicit_sz_dec is not None:
            try:
                cand = round_hl_price(c_mid, explicit_sz_dec, side=norm_side)
                if math.isfinite(cand) and cand > 0.0:
                    limit_px = cand
            except ValueError:
                limit_px = c_mid
        return PassiveLegExecutionQuote(
            coin=coin,
            side=norm_side,
            limit_px=float(limit_px),
            sz=0.0,
            notional_usd=0.0,
            tif="Alo",
            reduce_only=bool(reduce_only),
            mid_px=float(c_mid),
            fair_px=float(c_mid),
            reservation_px=float(c_mid),
            best_bid=float(c_bb),
            best_ask=float(c_ba),
            half_spread_bps=0.0,
            tkan_tilt_bps=0.0,
            maker_fee_bps=round(eff_fee, 4),
            fill_prob_est=0.0,
            expected_spread_capture_bps=0.0,
            expected_edge_bps=0.0,
            expected_net_edge_bps=0.0,
            effective_cost_bps=round(max(0.0, eff_fee), 4),
            post_only_safe=False,
            used_fallback=False,
            used_l2_fallback=False,
            fallback_reason=None,
            halt_reason="crossed_book",
        )

    if invalid_book is not None:
        raw_bb, raw_ba = invalid_book
        inv_bb = float(raw_bb) if (raw_bb is not None and math.isfinite(float(raw_bb))) else 0.0
        inv_ba = float(raw_ba) if (raw_ba is not None and math.isfinite(float(raw_ba))) else 0.0
        pos_cands = [x for x in (inv_bb, inv_ba) if x > 0.0]
        safe_mid = _safe_pos_finite_float(mid_px)
        safe_ref = _safe_pos_finite_float(reference_px)
        if safe_mid is not None:
            inv_mid = safe_mid
        elif safe_ref is not None:
            inv_mid = safe_ref
        elif len(pos_cands) == 2 and math.isfinite(0.5 * pos_cands[0] + 0.5 * pos_cands[1]):
            inv_mid = 0.5 * pos_cands[0] + 0.5 * pos_cands[1]
        elif pos_cands:
            inv_mid = pos_cands[0]
        else:
            inv_mid = 1.0
        limit_px = inv_mid
        if explicit_sz_dec is not None:
            try:
                cand = round_hl_price(inv_mid, explicit_sz_dec, side=norm_side)
                if math.isfinite(cand) and cand > 0.0:
                    limit_px = cand
            except ValueError:
                limit_px = inv_mid
        return PassiveLegExecutionQuote(
            coin=coin,
            side=norm_side,
            limit_px=float(limit_px),
            sz=0.0,
            notional_usd=0.0,
            tif="Alo",
            reduce_only=bool(reduce_only),
            mid_px=float(inv_mid),
            fair_px=float(inv_mid),
            reservation_px=float(inv_mid),
            best_bid=inv_bb,
            best_ask=inv_ba,
            half_spread_bps=0.0,
            tkan_tilt_bps=0.0,
            maker_fee_bps=round(eff_fee, 4),
            fill_prob_est=0.0,
            expected_spread_capture_bps=0.0,
            expected_edge_bps=0.0,
            expected_net_edge_bps=0.0,
            effective_cost_bps=round(max(0.0, eff_fee), 4),
            post_only_safe=False,
            used_fallback=False,
            used_l2_fallback=False,
            fallback_reason=None,
            halt_reason="invalid_book",
        )

    if snap is None:
        ref = mid_px if (mid_px is not None and math.isfinite(float(mid_px)) and float(mid_px) > 0.0) else reference_px
        if ref is not None and math.isfinite(float(ref)) and float(ref) > 0.0:
            m_px = float(ref)
            half = m_px * 0.5e-4
            bb = m_px - half
            ba = m_px + half
            snap = L2BookSnapshot(
                coin=coin,
                observed_ms=ts_ms,
                best_bid=bb,
                best_ask=ba,
                bid_sz1=1.0,
                ask_sz1=1.0,
                imbalance5=0.0,
                mid_px=m_px,
                microprice=m_px,
                book_spread_bps=(ba - bb) / m_px * 1e4,
            )
            used_fallback = True
            fallback_reason = "mid_px_fallback_no_l2"

    if snap is None:
        raise ValueError(f"Must provide valid L2 book, BBO, or positive mid_px/reference_px for {coin!r}")

    eff_kappa = (
        float(kappa_per_bp)
        if (kappa_per_bp is not None and math.isfinite(float(kappa_per_bp)) and float(kappa_per_bp) > 0.0)
        else (float(params.kappa) if params is not None else 0.35)
    )
    if not math.isfinite(eff_kappa) or eff_kappa <= 0.0:
        raise ValueError(f"kappa must be finite and > 0, got {eff_kappa!r}")
    if params is not None:
        gamma_val = float(params.gamma)
        if not math.isfinite(gamma_val) or gamma_val < 0.0:
            raise ValueError(f"params.gamma must be finite and >= 0, got {params.gamma!r}")
        for pname, pval in (
            ("min_half_spread_bps", params.min_half_spread_bps),
            ("max_half_spread_bps", params.max_half_spread_bps),
            ("min_edge_bps", params.min_edge_bps),
            ("max_lead_shift_bps", params.max_lead_shift_bps),
            ("tkan_tilt_weight", params.tkan_tilt_weight),
        ):
            if not math.isfinite(float(pval)):
                raise ValueError(f"params.{pname} must be finite, got {pval!r}")
    eff_horizon = max(1.0, horizon_val)
    base_d = params.to_dict() if params is not None else ASParams().to_dict()
    base_d["hip3_growth_mode"] = is_gm
    base_d["maker_fee_bps"] = eff_fee
    base_d["kappa"] = eff_kappa
    base_d["horizon_sec"] = eff_horizon
    base_d["max_inventory_usd"] = max(1.0, max_inv_val)
    base_d["min_book_spread_bps"] = 0.0  # Carry/Stat-Arb passive legs must execute even on tight majors
    base_d["exclude_compressed_majors"] = False
    base_d["min_order_usd"] = 0.0
    if params is None:
        base_d["min_half_spread_bps"] = 0.5
        base_d["min_edge_bps"] = 0.0
        base_d["max_book_spread_bps"] = max(250.0, snap.book_spread_bps + 1.0)
    else:
        base_d["max_book_spread_bps"] = max(float(params.max_book_spread_bps), snap.book_spread_bps + 1.0)
    eff_params = ASParams(**base_d)

    eff_spec = spec or AssetSpec(
        coin=coin,
        sz_decimals=explicit_sz_dec if explicit_sz_dec is not None else _infer_passive_sz_decimals(snap.mid_px),
        max_leverage=25,
        growth_mode=is_gm,
    )

    eff_inv_sz = inv_sz_val if inv_sz_val != 0.0 else (inv_usd_val / snap.mid_px if snap.mid_px > 0 else 0.0)

    eff_tkan_tilt = float(tkan_tilt_bps) if math.isfinite(float(tkan_tilt_bps)) else 0.0
    tkan_decayed = False
    if tkan_forecaster is not None and getattr(tkan_forecaster, "is_fitted", False):
        if tkan_feature_row is not None:
            raw_tkan = float(tkan_forecaster.predict_one(tkan_feature_row))
        else:
            from hl_quant.hl_lob_tkan import extract_lob_features_from_snapshot

            base_feats = extract_lob_features_from_snapshot(snap)
            n_lags = max(1, len(getattr(tkan_forecaster, "lags", (0,))))
            raw_tkan = float(tkan_forecaster.predict_one(base_feats * n_lags))
        if alpha_decay_monitor is not None:
            d_snap = alpha_decay_monitor.snapshot()
            tkan_decayed = d_snap.decayed
            raw_tkan = 0.0 if d_snap.decayed else raw_tkan * d_snap.confidence_scale
        eff_tkan_tilt += raw_tkan
    elif alpha_decay_monitor is not None:
        d_snap = alpha_decay_monitor.snapshot()
        tkan_decayed = d_snap.decayed
        eff_tkan_tilt = 0.0 if d_snap.decayed else eff_tkan_tilt * d_snap.confidence_scale

    dec = compute_as_quotes(
        snap,
        eff_spec,
        inventory_sz=eff_inv_sz,
        sigma_tau_bps=sigma_val,
        params=eff_params,
        tkan_tilt_bps=eff_tkan_tilt,
        tkan_decayed=tkan_decayed,
    )

    u = max(0.0, min(1.0, urgency_val))
    if norm_side == "buy":
        as_half = dec.bid_half_spread_bps if dec.bid_half_spread_bps > 0.0 else max(0.5, dec.half_spread_bps)
        as_px = min(dec.reservation_px * (1.0 - as_half * 1e-4), snap.best_bid)
        raw_px = (1.0 - u) * as_px + u * snap.best_bid
    else:
        as_half = dec.ask_half_spread_bps if dec.ask_half_spread_bps > 0.0 else max(0.5, dec.half_spread_bps)
        as_px = max(dec.reservation_px * (1.0 + as_half * 1e-4), snap.best_ask)
        raw_px = (1.0 - u) * as_px + u * snap.best_ask

    halt_reason = dec.halt_reason
    no_post_only_buy = False
    no_post_only_sell = False
    if explicit_sz_dec is not None:
        if norm_side == "buy":
            try:
                limit_px = round_hl_price(raw_px, explicit_sz_dec, side="buy")
            except ValueError:
                try:
                    limit_px = round_hl_price(snap.best_bid, explicit_sz_dec, side="buy")
                except ValueError:
                    limit_px = float(snap.best_bid)
                    no_post_only_buy = True
                    halt_reason = halt_reason or "one_tick_floor_no_post_only_buy"
            if not no_post_only_buy and limit_px >= snap.best_ask:
                tick = _hl_price_tick(snap.best_ask, explicit_sz_dec)
                cand_px: float | None = None
                if snap.best_ask - tick > 0.0:
                    try:
                        cand_px = round_hl_price(snap.best_ask - tick, explicit_sz_dec, side="buy")
                    except ValueError:
                        cand_px = None
                if cand_px is not None and cand_px > 0.0 and cand_px < snap.best_ask:
                    limit_px = cand_px
                else:
                    try:
                        limit_px = round_hl_price(snap.best_bid, explicit_sz_dec, side="buy")
                    except ValueError:
                        limit_px = float(snap.best_bid)
                    no_post_only_buy = True
                    halt_reason = halt_reason or "one_tick_floor_no_post_only_buy"
        else:
            try:
                limit_px = round_hl_price(raw_px, explicit_sz_dec, side="sell")
            except ValueError:
                try:
                    limit_px = round_hl_price(snap.best_ask, explicit_sz_dec, side="sell")
                except ValueError:
                    limit_px = float(snap.best_ask)
                    no_post_only_sell = True
                    halt_reason = halt_reason or "one_tick_floor_no_post_only_sell"
            if not no_post_only_sell and limit_px <= snap.best_bid:
                tick = _hl_price_tick(snap.best_bid, explicit_sz_dec)
                cand_px = None
                try:
                    cand_px = round_hl_price(snap.best_bid + tick, explicit_sz_dec, side="sell")
                except ValueError:
                    cand_px = None
                if cand_px is not None and math.isfinite(cand_px) and cand_px > snap.best_bid:
                    limit_px = cand_px
                else:
                    try:
                        limit_px = round_hl_price(snap.best_ask, explicit_sz_dec, side="sell")
                    except ValueError:
                        limit_px = float(snap.best_ask)
                    no_post_only_sell = True
                    halt_reason = halt_reason or "one_tick_floor_no_post_only_sell"
            if not no_post_only_sell and (
                (not math.isfinite(limit_px))
                or limit_px <= snap.best_bid
                or limit_px > max(raw_px, snap.best_ask) * 5.0
            ):
                limit_px = float(snap.best_ask)
                no_post_only_sell = True
                halt_reason = halt_reason or "one_tick_floor_no_post_only_sell"
    else:
        limit_px = float(raw_px)
        tick = max(1e-12, snap.mid_px * 1e-6)
        if snap.best_bid >= snap.best_ask:
            halt_reason = halt_reason or "locked_book_no_spec"
        if norm_side == "buy" and limit_px >= snap.best_ask:
            limit_px = min(snap.best_bid, snap.best_ask - tick) if snap.best_bid < snap.best_ask else (snap.best_ask - tick)
        elif norm_side == "sell" and limit_px <= snap.best_bid:
            limit_px = max(snap.best_ask, snap.best_bid + tick) if snap.best_bid < snap.best_ask else (snap.best_bid + tick)

    post_only_safe = (
        False
        if (no_post_only_buy or no_post_only_sell or halt_reason is not None)
        else ((limit_px < snap.best_ask) if norm_side == "buy" else (limit_px > snap.best_bid))
    )
    if norm_side == "buy":
        eff_half_sp = (snap.mid_px - limit_px) / snap.mid_px * 1e4
        delta_touch = max(0.0, (snap.best_bid - limit_px) / snap.mid_px * 1e4)
    else:
        eff_half_sp = (limit_px - snap.mid_px) / snap.mid_px * 1e4
        delta_touch = max(0.0, (limit_px - snap.best_ask) / snap.mid_px * 1e4)

    lam = max(1e-6, arrival_val) * math.exp(-max(0.01, eff_kappa) * delta_touch)
    fill_prob_est = max(0.0, min(1.0, 1.0 - math.exp(-lam * eff_horizon)))
    spread_cap_bps = eff_half_sp
    net_edge_bps = spread_cap_bps - eff_fee
    eff_cost_bps = max(0.0, eff_fee - spread_cap_bps)

    if halt_reason is not None or not post_only_safe:
        out_sz = 0.0
    elif sz_val is not None:
        out_sz = max(0.0, sz_val)
    elif notional_val > 0.0 and limit_px > 0.0:
        out_sz = notional_val / limit_px
    else:
        out_sz = 0.0
    if explicit_sz_dec is not None and out_sz > 0.0:
        out_sz = round_hl_size(out_sz, explicit_sz_dec)
    out_notional = round(out_sz * limit_px, 4) if out_sz > 0.0 else 0.0

    return PassiveLegExecutionQuote(
        coin=coin,
        side=norm_side,
        limit_px=limit_px,
        sz=out_sz,
        notional_usd=out_notional,
        tif="Alo",
        reduce_only=bool(reduce_only),
        mid_px=snap.mid_px,
        fair_px=dec.fair_px,
        reservation_px=dec.reservation_px,
        best_bid=snap.best_bid,
        best_ask=snap.best_ask,
        half_spread_bps=round(eff_half_sp, 4),
        tkan_tilt_bps=round(eff_tkan_tilt, 4),
        maker_fee_bps=round(eff_fee, 4),
        fill_prob_est=round(fill_prob_est, 4),
        expected_spread_capture_bps=round(spread_cap_bps, 4),
        expected_edge_bps=round(net_edge_bps, 4),
        expected_net_edge_bps=round(net_edge_bps, 4),
        effective_cost_bps=round(eff_cost_bps, 4),
        post_only_safe=bool(post_only_safe),
        used_fallback=bool(used_fallback),
        used_l2_fallback=bool(used_fallback),
        fallback_reason=fallback_reason,
        halt_reason=halt_reason,
    )
