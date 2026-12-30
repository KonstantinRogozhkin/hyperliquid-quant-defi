"""From target weights to sliced post-only orders: rebalance legs and unwinds of unquoted positions."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

from hl_quant.execution.testnet.parse import opt_float
from hl_quant.risk.precision import (
    _orphan_close_px,
    _size_within_cap,
    compute_kappa_alo_passive_px,
    compute_resilience_child_slice_plan,
    round_hl_price,
    round_hl_size,
)
from hl_quant.risk.violations import (
    AccountSnapshot,
    AssetSpec,
    BookTop,
    PlannedOrder,
    RiskLimits,
    effective_perp_equity_usd,
    is_funding_settlement_blackout,
    is_pre_settlement_neg_funding_trap,
)


def load_mm_calibration_kappa(data_root: Path | None) -> dict[str, dict[str, float]]:
    """Load empirical ``kappa_per_bp`` and ``empirical_sigma_1s_bps`` from ``hl_mm_calibration/calibration.json``."""
    if data_root is None:
        return {}
    cal_path = Path(data_root) / "hl_mm_calibration" / "calibration.json"
    if not cal_path.is_file():
        return {}
    try:
        raw = json.loads(cal_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, float]] = {}
    for coin, cal in raw.items():
        if not isinstance(cal, dict):
            continue
        try:
            kappa = float(cal.get("kappa_per_bp") or 0.0)
        except (TypeError, ValueError):
            kappa = 0.0
        try:
            sig = float(cal.get("empirical_sigma_1s_bps") or 0.0)
        except (TypeError, ValueError):
            sig = 0.0
        if math.isfinite(kappa) and kappa > 0.0:
            out[str(coin).strip().upper()] = {
                "kappa_per_bp": kappa,
                "empirical_sigma_1s_bps": sig if (math.isfinite(sig) and sig > 0.0) else 0.0,
            }
    return out


def _emit_sliced_alo_leg(
    coin: str,
    side: str,
    abs_delta_sz: float,
    limit_px: float,
    sz_decimals: int,
    *,
    reduce_only: bool,
    is_full_close: bool,
    max_child_usd: float,
    min_order_usd: float,
    ref_px: float | None = None,
    start_child_index: int = 0,
    top5_depth_usd: float | None = None,
    replenishment_half_life_sec: float = 2.0,
) -> list[PlannedOrder]:
    """Slice one pure-ALO leg into child orders, assigning exact remainder on full-close final slice."""
    if not (math.isfinite(abs_delta_sz) and abs_delta_sz > 0 and math.isfinite(limit_px) and limit_px > 0):
        return []
    eff_min_usd = 0.0 if is_full_close else float(min_order_usd)
    sizing_px = float(ref_px) if (ref_px is not None and math.isfinite(ref_px) and ref_px > 0) else limit_px
    total_sz = round_hl_size(abs_delta_sz, sz_decimals)
    if total_sz <= 0:
        return []
    delta_usd = abs_delta_sz * sizing_px
    if delta_usd < eff_min_usd:
        return []

    eff_max_child_usd = float(max_child_usd)
    rec_pause_sec = 0.0
    est_impact_bps = 0.0
    if top5_depth_usd is not None and math.isfinite(top5_depth_usd) and top5_depth_usd > 0.0:
        eff_max_child_usd, rec_pause_sec, est_impact_bps = compute_resilience_child_slice_plan(
            delta_usd,
            float(top5_depth_usd),
            replenishment_half_life_sec=replenishment_half_life_sec,
            base_max_child_usd=float(max_child_usd),
            min_order_usd=max(1.0, float(min_order_usd)),
        )

    n_slices = max(1, int(math.ceil(delta_usd / max(eff_max_child_usd, 1.0))))
    if is_full_close and n_slices > 1 and float(min_order_usd) > 0:
        # Hyperliquid only exempts reduceOnly < $10 when a SINGLE order closes 100% of the position;
        # cap slice count so every child slice meets min_order_usd (collapsing to 1 slice if < 2 * min_order_usd).
        max_valid_slices = max(1, int(math.floor((total_sz * limit_px) / float(min_order_usd))))
        n_slices = min(n_slices, max_valid_slices)
    base_slice_sz = round_hl_size(total_sz / n_slices, sz_decimals)
    if base_slice_sz <= 0 or (not is_full_close and base_slice_sz * limit_px < eff_min_usd):
        base_slice_sz = total_sz
        n_slices = 1
    if not is_full_close:
        # Slices are counted at the mid, the order is sent at its own price.
        base_slice_sz = _size_within_cap(base_slice_sz, limit_px, float(max_child_usd), sz_decimals)
    if base_slice_sz <= 0 or (not is_full_close and base_slice_sz * limit_px < eff_min_usd):
        return []
    if n_slices <= 1:
        rec_pause_sec = 0.0

    out: list[PlannedOrder] = []
    if is_full_close and n_slices > 1:
        factor = 10 ** max(0, int(sz_decimals))
        total_lots = int(round(total_sz * factor))
        q_lots, r_lots = divmod(total_lots, n_slices)
        sum_prev_sz = 0.0
        for idx in range(n_slices):
            if idx < n_slices - 1:
                lots_i = q_lots + (1 if idx >= (n_slices - r_lots) and r_lots > 0 else 0)
                sz_i = lots_i / factor
                sum_prev_sz += sz_i
            else:
                sz_i = round_hl_size(max(0.0, total_sz - sum_prev_sz) + 1e-12, sz_decimals)
            if sz_i <= 0:
                continue
            out.append(
                PlannedOrder(
                    coin=coin,
                    side=side,
                    limit_px=limit_px,
                    sz=sz_i,
                    notional_usd=round(sz_i * limit_px, 2),
                    tif="Alo",
                    reduce_only=True,
                    child_index=start_child_index + len(out),
                    recommended_pause_sec=rec_pause_sec if len(out) > 0 else 0.0,
                    est_concave_impact_bps=est_impact_bps,
                )
            )
        return out

    for idx in range(n_slices):
        out.append(
            PlannedOrder(
                coin=coin,
                side=side,
                limit_px=limit_px,
                sz=base_slice_sz,
                notional_usd=round(base_slice_sz * limit_px, 2),
                tif="Alo",
                reduce_only=reduce_only,
                child_index=start_child_index + idx,
                recommended_pause_sec=rec_pause_sec if idx > 0 else 0.0,
                est_concave_impact_bps=est_impact_bps,
            )
        )
    return out


def _passive_alo_limit_px(
    coin: str,
    side: str,
    bid: float,
    ask: float,
    spec: AssetSpec,
    *,
    notional_usd: float = 0.0,
    inventory_sz: float = 0.0,
    reduce_only: bool = False,
    ref_px: float | None = None,
    max_collar_pct: float = 3.0,
    apply_collar: bool = True,
    l2_book: tuple[list[tuple[float, float]], list[tuple[float, float]]] | None = None,
    now_ms: int | None = None,
) -> float | None:
    """Compute Post-Only ALO limit price via lazy A-S + T-KAN passive execution helper.

    Lazily imports ``compute_passive_execution_quote`` inside the function to prevent a
    top-level circular import with ``hl_mm_avellaneda_stoikov``.
    """
    from hl_quant.hl_mm_avellaneda_stoikov import compute_passive_execution_quote

    if bid is None or ask is None or isinstance(bid, bool) or isinstance(ask, bool):
        return None
    try:
        bid_f = float(bid)
        ask_f = float(ask)
    except (TypeError, ValueError):
        return None
    safe_ref_px: float | None = None
    if ref_px is not None and not isinstance(ref_px, bool):
        try:
            ref_cand = float(ref_px)
            if math.isfinite(ref_cand) and ref_cand > 0.0:
                safe_ref_px = ref_cand
        except (TypeError, ValueError):
            safe_ref_px = None
    mid = 0.5 * (bid_f + ask_f)
    if (
        not math.isfinite(bid_f)
        or not math.isfinite(ask_f)
        or not math.isfinite(mid)
        or bid_f <= 0.0
        or ask_f <= 0.0
        or bid_f > ask_f
        or mid <= 0.0
    ):
        return None
    spread_bps = ((ask_f - bid_f) / mid) * 10_000.0
    if not math.isfinite(spread_bps):
        return None
    eff_urgency = 1.0 if spread_bps <= 3.0 else 0.75
    quote = compute_passive_execution_quote(
        coin,
        side,
        l2_book=l2_book,
        best_bid=bid_f,
        best_ask=ask_f,
        reference_px=safe_ref_px,
        spec=spec,
        notional_usd=max(0.0, float(notional_usd)),
        inventory_sz=float(inventory_sz),
        urgency=eff_urgency,
        reduce_only=bool(reduce_only),
        now_ms=now_ms,
    )
    if quote.halt_reason is not None or not quote.post_only_safe or not math.isfinite(quote.limit_px) or quote.limit_px <= 0.0:
        return None
    px = float(quote.limit_px)
    if reduce_only and apply_collar and max_collar_pct > 0.0 and safe_ref_px is not None:
        collar_frac = max(0.0, float(max_collar_pct) / 100.0)
        if side == "sell":
            collared = max(px, safe_ref_px * (1.0 - collar_frac))
        else:
            collared = min(px, safe_ref_px * (1.0 + collar_frac))
        try:
            px = round_hl_price(collared, spec.sz_decimals, side=side)
        except ValueError:
            return None
        if (side == "buy" and px >= ask_f) or (side == "sell" and px <= bid_f):
            return None
    return px


def plan_rebalance_orders(
    account: AccountSnapshot,
    target_weights: dict[str, float],
    meta: dict[str, AssetSpec],
    bbo: dict[str, tuple[float, float, int]],
    limits: RiskLimits,
    *,
    funding_apr_by_coin: dict[str, float] | None = None,
    now_ms: int | None = None,
    exclude_coins: set[str] | None = None,
    reference_px: dict[str, float] | None = None,
    apply_exit_collar: bool = True,
    mm_calibration: dict[str, dict[str, float]] | None = None,
) -> list[PlannedOrder]:
    """Reconcile live Testnet positions vs target weights and emit sliced post-only ``ALO`` child orders.

    ``exclude_coins`` are coins owned by another engine on the shared address (e.g. MM inventory);
    their positions are left untouched even if they appear in ``target_weights``.
    Sign-reversing rebalances (``cur_sz * target_sz < 0``) are split into a ``reduce_only=True``
    close leg (``cur_sz -> 0``) plus a ``reduce_only=False`` open leg (``0 -> target_sz``) so entry
    gates never strand an existing opposite-sign position.
    """
    excluded = set(exclude_coins or ())
    blocked_upper = {str(c).strip().upper() for c in limits.blocked_coins if str(c).strip()}
    all_coins = sorted((set(account.positions_sz.keys()) | set(target_weights.keys())) - excluded)
    planned: list[PlannedOrder] = []
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    fund_map = funding_apr_by_coin or {}
    refs = reference_px or {}
    perp_eq = max(0.0, effective_perp_equity_usd(account))

    for coin in all_coins:
        if coin not in meta or coin not in bbo:
            continue
        spec = meta[coin]
        bbo_entry = bbo[coin]
        if not isinstance(bbo_entry, (tuple, list)) or len(bbo_entry) != 3:
            continue
        raw_bid, raw_ask, _ = bbo_entry
        if raw_bid is None or raw_ask is None or isinstance(raw_bid, bool) or isinstance(raw_ask, bool):
            continue
        bid = opt_float(raw_bid)
        ask = opt_float(raw_ask)
        if bid is None or ask is None:
            continue
        mid = 0.5 * (bid + ask)
        if (
            not math.isfinite(bid)
            or not math.isfinite(ask)
            or not math.isfinite(mid)
            or bid <= 0.0
            or ask <= 0.0
            or bid > ask
            or mid <= 0.0
        ):
            continue
        raw_ref = refs.get(coin)
        coin_ref: float | None = None
        if raw_ref is not None and not isinstance(raw_ref, bool):
            try:
                ref_f = float(raw_ref)
                if math.isfinite(ref_f) and ref_f > 0.0:
                    coin_ref = ref_f
            except (TypeError, ValueError):
                coin_ref = None

        cur_sz = float(account.positions_sz.get(coin, 0.0))
        target_w = float(target_weights.get(coin, 0.0))
        if (spec.only_isolated and not limits.allow_only_isolated) or coin.strip().upper() in blocked_upper:
            # Skip opening isolated-only or denylisted markets; cleanly unwind if already held.
            target_w = 0.0
        target_sz = (perp_eq * target_w) / mid

        # Split sign-flip rebalances into (1) full reduce-only close to 0 + (2) fresh entry from 0.
        if abs(cur_sz) > 1e-12 and abs(target_sz) > 1e-12 and (cur_sz > 0) != (target_sz > 0):
            close_side = "sell" if cur_sz > 0 else "buy"
            close_px = _passive_alo_limit_px(
                coin,
                close_side,
                bid,
                ask,
                spec,
                notional_usd=abs(cur_sz) * mid,
                inventory_sz=cur_sz,
                reduce_only=True,
                ref_px=coin_ref,
                max_collar_pct=limits.max_exit_oracle_collar_pct,
                apply_collar=apply_exit_collar,
                now_ms=ts_ms,
            )
            close_orders: list[PlannedOrder] = []
            if close_px is not None:
                close_orders = _emit_sliced_alo_leg(
                    coin,
                    close_side,
                    abs(cur_sz),
                    close_px,
                    spec.sz_decimals,
                    reduce_only=True,
                    is_full_close=True,
                    max_child_usd=limits.max_child_usd,
                    min_order_usd=limits.min_order_usd,
                    ref_px=mid,
                    start_child_index=0,
                )
                planned.extend(close_orders)

            open_side = "buy" if target_sz > 0 else "sell"
            if open_side == "buy" and is_pre_settlement_neg_funding_trap(ts_ms, fund_map.get(coin, 0.0), limits):
                continue
            if is_funding_settlement_blackout(ts_ms, limits):
                continue
            cal_c = (mm_calibration or {}).get(coin.strip().upper()) if limits.use_kappa_alo_offset else None
            if cal_c is not None:
                open_px = compute_kappa_alo_passive_px(
                    open_side,
                    bid,
                    ask,
                    spec.sz_decimals,
                    kappa_per_bp=cal_c.get("kappa_per_bp"),
                    sigma_1s_bps=cal_c.get("empirical_sigma_1s_bps"),
                )
            else:
                open_px = _passive_alo_limit_px(
                    coin,
                    open_side,
                    bid,
                    ask,
                    spec,
                    notional_usd=abs(target_sz) * mid,
                    inventory_sz=0.0,
                    reduce_only=False,
                    ref_px=coin_ref,
                    now_ms=ts_ms,
                )
                if open_px is None:
                    continue
            planned.extend(
                _emit_sliced_alo_leg(
                    coin,
                    open_side,
                    abs(target_sz),
                    open_px,
                    spec.sz_decimals,
                    reduce_only=False,
                    is_full_close=False,
                    max_child_usd=limits.max_child_usd,
                    min_order_usd=limits.min_order_usd,
                    ref_px=mid,
                    start_child_index=len(close_orders),
                )
            )
            continue

        delta_sz = target_sz - cur_sz
        if abs(delta_sz) <= 1e-12:
            continue
        side = "buy" if delta_sz > 0 else "sell"
        reduce_only = (cur_sz > 0 and side == "sell" and target_sz >= -1e-12) or (
            cur_sz < 0 and side == "buy" and target_sz <= 1e-12
        )
        is_full_close = bool(reduce_only and abs(target_sz) <= 1e-12 and abs(cur_sz) > 1e-12)
        if side == "buy" and not reduce_only and is_pre_settlement_neg_funding_trap(ts_ms, fund_map.get(coin, 0.0), limits):
            # Defer naive pre-:00 long entry on extreme negative funding until after :00 unwind
            continue
        if not reduce_only and is_funding_settlement_blackout(ts_ms, limits):
            # Defer non-urgent ALO opens during 59:30-00:30 UTC settlement micro-volatility
            continue
        cal_c = (mm_calibration or {}).get(coin.strip().upper()) if (not reduce_only and limits.use_kappa_alo_offset) else None
        if cal_c is not None:
            limit_px = compute_kappa_alo_passive_px(
                side,
                bid,
                ask,
                spec.sz_decimals,
                kappa_per_bp=cal_c.get("kappa_per_bp"),
                sigma_1s_bps=cal_c.get("empirical_sigma_1s_bps"),
            )
        else:
            limit_px = _passive_alo_limit_px(
                coin,
                side,
                bid,
                ask,
                spec,
                notional_usd=abs(delta_sz) * mid,
                inventory_sz=cur_sz,
                reduce_only=reduce_only,
                ref_px=coin_ref,
                max_collar_pct=limits.max_exit_oracle_collar_pct,
                apply_collar=apply_exit_collar,
                now_ms=ts_ms,
            )
            if limit_px is None:
                continue
        planned.extend(
            _emit_sliced_alo_leg(
                coin,
                side,
                abs(delta_sz),
                limit_px,
                spec.sz_decimals,
                reduce_only=reduce_only,
                is_full_close=is_full_close,
                max_child_usd=limits.max_child_usd,
                min_order_usd=limits.min_order_usd,
                ref_px=mid,
                start_child_index=0,
            )
        )
    return planned


ORPHAN_MIN_CLOSE_USD = 0.0


def plan_orphan_unwind_orders(
    account: AccountSnapshot,
    meta: dict[str, AssetSpec],
    bbo: dict[str, tuple[float, float, int]],
    book_tops: dict[str, BookTop] | None,
    reference_px: dict[str, float] | None,
    *,
    limits: RiskLimits = RiskLimits(),
    exclude_coins: set[str] | None = None,
    target_weights: dict[str, float] | None = None,
) -> list[PlannedOrder]:
    """Reduce-only ALO orders unwinding positions on coins that lack a two-sided Testnet book.

    The regular planner skips such coins, so without this they would never be reduced (orphans
    keep accruing funding and mark risk). ``target_weights`` holds the strategy's desired weight
    for such coins (if any): a holding of the same sign and within the desired size (valued at the
    oracle) is kept; only the excess is unwound, and opposite-sign / untargeted holdings are closed.
    """
    tops = book_tops or {}
    refs = reference_px or {}
    targets = target_weights or {}
    excluded = set(exclude_coins or ())
    perp_eq = max(0.0, effective_perp_equity_usd(account))
    planned: list[PlannedOrder] = []
    for coin in sorted(account.positions_sz):
        cur_sz = float(account.positions_sz.get(coin, 0.0) or 0.0)
        if abs(cur_sz) <= 1e-12 or coin in bbo or coin in excluded or coin not in meta:
            continue
        spec = meta[coin]
        bid, ask, _ = tops.get(coin, (None, None, 0))
        ref = refs.get(coin)
        ref_px = float(ref) if ref is not None and math.isfinite(float(ref)) and float(ref) > 0 else None
        if ref_px is None:
            continue  # require a valid oracle anchor before pricing an orphan unwind
        desired_w = float(targets.get(coin, 0.0) or 0.0)
        desired_sz = (perp_eq * desired_w / ref_px) if abs(desired_w) > 1e-12 else 0.0
        if desired_sz * cur_sz > 0:
            excess = abs(cur_sz) - abs(desired_sz)
            if excess <= 0:
                continue
        else:
            excess = abs(cur_sz)
        is_full_close = abs(desired_sz) <= 1e-12 or excess >= abs(cur_sz) - 1e-12
        side = "sell" if cur_sz > 0 else "buy"
        limit_px = _orphan_close_px(side, bid, ask, ref_px, spec.sz_decimals)
        if limit_px is None:
            continue
        planned.extend(
            _emit_sliced_alo_leg(
                coin,
                side,
                excess,
                limit_px,
                spec.sz_decimals,
                reduce_only=True,
                is_full_close=is_full_close,
                max_child_usd=limits.max_child_usd,
                min_order_usd=limits.min_order_usd,
                start_child_index=0,
            )
        )
    return planned


def orphan_residual_notional_usd(
    account: AccountSnapshot,
    meta: dict[str, AssetSpec],
    bbo: dict[str, tuple[float, float, int]],
    book_tops: dict[str, BookTop] | None,
    reference_px: dict[str, float] | None,
    *,
    limits: RiskLimits = RiskLimits(),
    exclude_coins: set[str] | None = None,
    target_weights: dict[str, float] | None = None,
    assume_unwinds_fill: bool = False,
) -> dict[str, float]:
    """Signed USD notional each unquoted position carries into gross-leverage & neutrality budgets.

    Passive ``Alo`` unwind orders placed on an unquoted/empty book (``coin not in bbo``) rest
    passively and do NOT fill immediately, so ``keep_frac = 1.0`` until ``clearinghouseState``
    confirms the position has actually decreased (preventing ``gross_leverage`` breaches when
    sizing new quoted entries alongside unquoted orphans).
    """
    planned: dict[str, float] = {}
    if assume_unwinds_fill:
        for o in plan_orphan_unwind_orders(
            account,
            meta,
            bbo,
            book_tops,
            reference_px,
            limits=limits,
            exclude_coins=exclude_coins,
            target_weights=target_weights,
        ):
            planned[o.coin] = planned.get(o.coin, 0.0) + o.sz
    out: dict[str, float] = {}
    for coin, cur_sz in account.positions_sz.items():
        cur = float(cur_sz or 0.0)
        if abs(cur) <= 1e-12 or coin in bbo:
            continue
        ref = float(reference_px[coin]) if (reference_px and coin in reference_px and reference_px[coin] is not None) else 0.0
        if math.isfinite(ref) and ref > 0.0:
            ntl = cur * ref
        else:
            raw_ntl = float(account.position_notional_usd.get(coin, 0.0) or 0.0)
            ntl = math.copysign(abs(raw_ntl), cur) if raw_ntl != 0.0 else 0.0
        keep_frac = max(0.0, 1.0 - planned.get(coin, 0.0) / abs(cur)) if assume_unwinds_fill else 1.0
        out[coin] = ntl * keep_frac
    return out
