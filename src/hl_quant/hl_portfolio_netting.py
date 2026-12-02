"""Cross-Sleeve Portfolio Netting (internal delta offsetting across Autopilot sleeves).

Inspired by Neutral Trade's daily batching & netting architecture: when e.g. ``spot_perp_paper``
holds a short ETH perp leg (-$10k) and ``crisis_cta`` opens a long ETH perp leg (+$4k),
internal netting sends only the net -$6k delta to the exchange instead of paying double spread
and taker/maker fees on offsetting legs.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any


def _f(v: object, default: float = 0.0) -> float:
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def compute_netted_portfolio_targets(
    sleeve_targets_usd: dict[str, dict[str, float]],
    *,
    est_fee_bps: float = 5.0,
) -> dict[str, Any]:
    """Aggregate signed per-coin USD targets across sleeves and compute internal netting savings."""
    all_coins: set[str] = set()
    for cmap in sleeve_targets_usd.values():
        if isinstance(cmap, dict):
            all_coins.update(str(c) for c in cmap.keys() if c)

    per_coin: list[dict[str, Any]] = []
    gross_tot = 0.0
    net_tot = 0.0

    for coin in sorted(all_coins):
        by_sleeve: dict[str, float] = {}
        gross_c = 0.0
        net_c = 0.0
        for sname, cmap in sleeve_targets_usd.items():
            val = _f((cmap or {}).get(coin))
            if abs(val) <= 1e-6:
                continue
            by_sleeve[sname] = round(val, 2)
            gross_c += abs(val)
            net_c += val
        offset_c = max(0.0, gross_c - abs(net_c))
        gross_tot += gross_c
        net_tot += abs(net_c)
        if gross_c > 0.0:
            per_coin.append(
                {
                    "coin": coin,
                    "gross_notional_usd": round(gross_c, 2),
                    "net_notional_usd": round(net_c, 2),
                    "netted_offset_usd": round(offset_c, 2),
                    "sleeves": by_sleeve,
                }
            )

    per_coin.sort(key=lambda r: (-r["netted_offset_usd"], -r["gross_notional_usd"]))
    offset_tot = max(0.0, gross_tot - net_tot)
    eff_pct = round((offset_tot / gross_tot * 100.0), 2) if gross_tot > 0.0 else 0.0
    fee_savings = round(offset_tot * (max(0.0, est_fee_bps) / 1e4), 4)
    return {
        "gross_order_notional_usd": round(gross_tot, 2),
        "net_order_notional_usd": round(net_tot, 2),
        "netted_offset_usd": round(offset_tot, 2),
        "netting_efficiency_pct": eff_pct,
        "estimated_fee_savings_usd": fee_savings,
        "per_coin": per_coin,
    }


def compute_pretrade_net_deltas(
    sleeve_targets_by_coin: dict[str, dict[str, float]],
    current_positions_by_coin: dict[str, float] | None = None,
    *,
    est_fee_bps: float = 5.0,
) -> dict[str, Any]:
    """Aggregate signed per-coin sleeve targets before execution and return netted order deltas + bps savings."""
    cur_map = {str(k): _f(v) for k, v in (current_positions_by_coin or {}).items() if k}
    all_coins: set[str] = set(cur_map.keys())
    for cmap in sleeve_targets_by_coin.values():
        if isinstance(cmap, dict):
            all_coins.update(str(c) for c in cmap.keys() if c)

    netted_orders: list[dict[str, Any]] = []
    net_targets_by_coin: dict[str, float] = {}
    gross_target_tot = 0.0
    net_target_tot = 0.0
    total_net_order_usd = 0.0

    for coin in sorted(all_coins):
        gross_c = 0.0
        net_c = 0.0
        for cmap in sleeve_targets_by_coin.values():
            val = _f((cmap or {}).get(coin))
            if abs(val) <= 1e-6:
                continue
            gross_c += abs(val)
            net_c += val
        cur_c = cur_map.get(coin, 0.0)
        delta_c = net_c - cur_c
        gross_target_tot += gross_c
        net_target_tot += abs(net_c)
        if abs(net_c) > 1e-6:
            net_targets_by_coin[coin] = round(net_c, 2)
        if abs(delta_c) > 1e-6:
            total_net_order_usd += abs(delta_c)
            netted_orders.append(
                {
                    "coin": coin,
                    "side": "BUY" if delta_c > 0.0 else "SELL",
                    "delta_usd": round(delta_c, 2),
                    "abs_delta_usd": round(abs(delta_c), 2),
                    "target_net_usd": round(net_c, 2),
                    "current_usd": round(cur_c, 2),
                }
            )

    offset_tot = max(0.0, gross_target_tot - net_target_tot)
    eff_pct = round((offset_tot / gross_target_tot * 100.0), 2) if gross_target_tot > 0.0 else 0.0
    savings_bps = round((max(0.0, est_fee_bps) * (offset_tot / gross_target_tot)), 4) if gross_target_tot > 0.0 else 0.0
    fee_savings_usd = round(offset_tot * (max(0.0, est_fee_bps) / 1e4), 4)
    return {
        "netted_orders": netted_orders,
        "net_targets_by_coin": net_targets_by_coin,
        "gross_target_notional_usd": round(gross_target_tot, 2),
        "net_target_notional_usd": round(net_target_tot, 2),
        "netted_offset_usd": round(offset_tot, 2),
        "total_net_order_usd": round(total_net_order_usd, 2),
        "netting_efficiency_pct": eff_pct,
        "netting_cost_savings_bps": savings_bps,
        "estimated_fee_savings_usd": fee_savings_usd,
    }


def _canon_hl_coin(raw: object) -> str:
    """Normalize HyperCore ticker while preserving case-sensitive kilo prefixes (``kPEPE``, ``kBONK``, ...)."""
    s = str(raw or "").strip()
    if not s:
        return ""
    if len(s) >= 2 and s[0] == "k" and s[1:].isupper():
        return s
    return s.upper()


def build_autopilot_netting_snapshot(
    data_root: Path,
    autopilot_state: dict[str, Any],
    *,
    now_ms: int | None = None,
    est_fee_bps: float = 5.0,
) -> dict[str, Any]:
    """Extract live signed perp exposures across Autopilot sleeves and persist ``netting_snapshot.json``."""
    alloc = autopilot_state.get("sleeve_allocations_usd") or {}
    sleeve_targets: dict[str, dict[str, float]] = {}

    # 1. Crisis-CTA signed weights
    cta_alloc = _f(alloc.get("crisis_cta"))
    cta_w = ((autopilot_state.get("cta_state") or {}).get("weights") or {}) if isinstance(autopilot_state.get("cta_state"), dict) else {}
    if cta_alloc > 0.0 and isinstance(cta_w, dict):
        sleeve_targets["crisis_cta"] = {
            _canon_hl_coin(c): round(cta_alloc * _f(w), 2)
            for c, w in cta_w.items()
            if abs(_f(w)) > 1e-6 and _canon_hl_coin(c)
        }

    # 2. Spot+Perp short perp legs (scaled to Autopilot allocation)
    sp_alloc = _f(alloc.get("spot_perp_paper"))
    sp_st = _read_json(data_root / "hl_spot_perp_paper" / "state.json")
    if sp_alloc > 0.0 and isinstance(sp_st, dict) and _f(sp_st.get("equity_usd")) > 0.0:
        scale = sp_alloc / _f(sp_st.get("equity_usd"))
        sp_map: dict[str, float] = {}
        for base, p in (sp_st.get("positions") or {}).items():
            if isinstance(p, dict):
                # Short perp leg on HL
                ntl = abs(_f(p.get("perp_notional_usd"))) * scale
                cn = _canon_hl_coin(base)
                if ntl > 0.0 and cn:
                    sp_map[cn] = round(sp_map.get(cn, 0.0) - ntl, 2)
        if sp_map:
            sleeve_targets["spot_perp_paper"] = sp_map

    # 3. Cross-DEX HL legs
    cd_alloc = _f(alloc.get("cross_dex_paper"))
    cd_st = _read_json(data_root / "hl_cross_dex_paper" / "state.json")
    if cd_alloc > 0.0 and isinstance(cd_st, dict) and _f(cd_st.get("equity_usd")) > 0.0:
        scale = cd_alloc / _f(cd_st.get("equity_usd"))
        cd_map: dict[str, float] = {}
        for coin, p in (cd_st.get("positions") or {}).items():
            if isinstance(p, dict):
                dir_low = str(p.get("direction") or "").lower().replace("_", " ")
                hl_sign = _f(p.get("hl_sign"), 1.0 if "long hl" in dir_low else -1.0)
                ntl = abs(_f(p.get("hl_notional_usd"), _f(p.get("leg_notional_usd")))) * scale
                cn = _canon_hl_coin(coin)
                if ntl > 0.0 and cn:
                    cd_map[cn] = round(cd_map.get(cn, 0.0) + hl_sign * ntl, 2)
        if cd_map:
            sleeve_targets["cross_dex_paper"] = cd_map

    # 4. CEX x DEX HL legs
    cxd_alloc = _f(alloc.get("cex_dex_paper"))
    cxd_st = _read_json(data_root / "hl_cex_dex_paper" / "state.json")
    if cxd_alloc > 0.0 and isinstance(cxd_st, dict) and _f(cxd_st.get("equity_usd")) > 0.0:
        scale = cxd_alloc / _f(cxd_st.get("equity_usd"))
        cxd_map: dict[str, float] = {}
        for coin, p in (cxd_st.get("positions") or {}).items():
            if isinstance(p, dict):
                dir_low = str(p.get("direction") or "").lower().replace("_", " ")
                hl_sign = _f(p.get("hl_sign"), 1.0 if "long hl" in dir_low else -1.0)
                ntl = abs(_f(p.get("hl_notional_usd"), _f(p.get("leg_notional_usd")))) * scale
                cn = _canon_hl_coin(coin)
                if ntl > 0.0 and cn:
                    cxd_map[cn] = round(cxd_map.get(cn, 0.0) + hl_sign * ntl, 2)
        if cxd_map:
            sleeve_targets["cex_dex_paper"] = cxd_map

    # 5. Stat-Arb Pairs (both legs on HyperCore; keep "stat_arb_paper" key and track intra-sleeve offsets)
    sa_alloc = _f(alloc.get("stat_arb_paper"))
    sa_st = _read_json(data_root / "hl_stat_arb_paper" / "state.json")
    intra_offset_by_coin: dict[str, float] = {}
    if sa_alloc > 0.0 and isinstance(sa_st, dict) and _f(sa_st.get("equity_usd")) > 0.0:
        scale = sa_alloc / _f(sa_st.get("equity_usd"))
        sa_raw: dict[str, float] = {}
        sa_gross_by_coin: dict[str, float] = {}
        for p in (sa_st.get("positions") or {}).values():
            if not isinstance(p, dict):
                continue
            coin_a = _canon_hl_coin(p.get("coin_a"))
            coin_b = _canon_hl_coin(p.get("coin_b"))
            sign_a = _f(p.get("sign_a"), 1.0)
            ntl_a = abs(_f(p.get("notional_a_usd"))) * scale
            ntl_b = abs(_f(p.get("notional_b_usd"))) * scale
            if coin_a and ntl_a > 0.0:
                sa_raw[coin_a] = sa_raw.get(coin_a, 0.0) + sign_a * ntl_a
                sa_gross_by_coin[coin_a] = sa_gross_by_coin.get(coin_a, 0.0) + ntl_a
            if coin_b and ntl_b > 0.0:
                sa_raw[coin_b] = sa_raw.get(coin_b, 0.0) - sign_a * ntl_b
                sa_gross_by_coin[coin_b] = sa_gross_by_coin.get(coin_b, 0.0) + ntl_b
        for c, g_val in sa_gross_by_coin.items():
            off = max(0.0, g_val - abs(sa_raw.get(c, 0.0)))
            if off > 1e-2:
                intra_offset_by_coin[c] = round(off, 2)
        sa_map = {c: round(v, 2) for c, v in sa_raw.items() if abs(v) > 1e-2}
        if sa_map:
            sleeve_targets["stat_arb_paper"] = sa_map

    # 6. Micro-Alpha Paper (filled active positions + settlement positions; skip resting unfilled ALO limits)
    ma_alloc = _f(alloc.get("micro_alpha_paper"))
    ma_st = _read_json(data_root / "hl_micro_alpha_paper" / "state.json")
    if ma_alloc > 0.0 and isinstance(ma_st, dict) and _f(ma_st.get("equity_usd")) > 0.0:
        scale = ma_alloc / _f(ma_st.get("equity_usd"))
        ma_raw: dict[str, float] = {}
        ma_gross_by_coin: dict[str, float] = {}
        for book_key in ("positions", "settlement_positions"):
            book = ma_st.get(book_key)
            if not isinstance(book, dict):
                continue
            for key, p in book.items():
                if not isinstance(p, dict):
                    continue
                if str(p.get("status") or "").strip().lower() == "resting_alo":
                    continue
                cn = _canon_hl_coin(p.get("coin") or p.get("symbol") or key)
                ntl = abs(_f(p.get("notional_usd"))) * scale
                if not cn or ntl <= 0.0:
                    continue
                side = str(p.get("side") or "").strip().lower()
                sgn = -1.0 if side in {"short", "sell", "s"} else 1.0
                ma_raw[cn] = ma_raw.get(cn, 0.0) + sgn * ntl
                ma_gross_by_coin[cn] = ma_gross_by_coin.get(cn, 0.0) + ntl
        for c, g_val in ma_gross_by_coin.items():
            off = max(0.0, g_val - abs(ma_raw.get(c, 0.0)))
            if off > 1e-2:
                intra_offset_by_coin[c] = round(intra_offset_by_coin.get(c, 0.0) + off, 2)
        ma_map = {c: round(v, 2) for c, v in ma_raw.items() if abs(v) > 1e-2}
        if ma_map:
            sleeve_targets["micro_alpha_paper"] = ma_map

    report = compute_netted_portfolio_targets(sleeve_targets, est_fee_bps=est_fee_bps)
    if intra_offset_by_coin:
        extra_off = sum(intra_offset_by_coin.values())
        by_c_row = {str(r["coin"]): r for r in report["per_coin"]}
        for c, off_v in intra_offset_by_coin.items():
            if c in by_c_row:
                by_c_row[c]["gross_notional_usd"] = round(float(by_c_row[c]["gross_notional_usd"]) + off_v, 2)
                by_c_row[c]["netted_offset_usd"] = round(float(by_c_row[c]["netted_offset_usd"]) + off_v, 2)
        report["per_coin"].sort(key=lambda r: (-r["netted_offset_usd"], -r["gross_notional_usd"]))
        gross_tot = round(report["gross_order_notional_usd"] + extra_off, 2)
        offset_tot = round(report["netted_offset_usd"] + extra_off, 2)
        report["gross_order_notional_usd"] = gross_tot
        report["netted_offset_usd"] = offset_tot
        report["netting_efficiency_pct"] = round((offset_tot / gross_tot * 100.0), 2) if gross_tot > 0.0 else 0.0
        report["estimated_fee_savings_usd"] = round(offset_tot * (max(0.0, est_fee_bps) / 1e4), 4)
        report["intra_sleeve_offset_usd"] = round(extra_off, 2)
    same_sign_coins: list[str] = []
    opp_sign_coins: list[str] = []
    for r in report.get("per_coin") or []:
        sl_map = r.get("sleeves") or {}
        vals = [float(v) for v in sl_map.values() if abs(float(v)) > 1e-6]
        if len(vals) >= 2:
            if any(v > 0.0 for v in vals) and any(v < 0.0 for v in vals):
                opp_sign_coins.append(str(r["coin"]))
            else:
                same_sign_coins.append(str(r["coin"]))
    report["multi_sleeve_coins_count"] = len(same_sign_coins) + len(opp_sign_coins)
    report["same_sign_overlap_coins"] = same_sign_coins
    report["opposite_sign_overlap_coins"] = opp_sign_coins
    if now_ms is not None:
        report["observed_at_ms"] = int(now_ms)
        report["observed_at_utc"] = datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    _write_json_atomic(data_root / "hl_autopilot" / "netting_snapshot.json", report)
    return report


def check_subaccount_stp_conflicts(
    candidate_orders: list[Any],
    resting_orders_by_subaccount: dict[str, list[dict[str, Any]]] | None,
    *,
    own_subaccount: str | None = None,
) -> tuple[list[Any], list[dict[str, Any]]]:
    """Filter candidate orders that would self-trade or cross opposite-side orders on sibling sub-accounts.

    Accepts ``PlannedOrder`` instances (attributes ``coin``, ``side``, ``limit_px``, ``reduce_only``)
    or plain dicts. Returns ``(allowed_orders, stp_conflicts)``. Reduce-only emergency unwinds are
    only blocked if their limit price directly crosses or equals a sibling sub-account's resting order;
    new entry orders are blocked whenever a sibling sub-account rests an opposite-side quote that could
    cross or match at ``limit_px``.
    """
    if not candidate_orders or not resting_orders_by_subaccount:
        return list(candidate_orders), []

    own_norm = str(own_subaccount or "").strip().lower()
    # Map coin -> (min_foreign_ask, max_foreign_bid, subaccounts)
    foreign_asks: dict[str, tuple[float, str]] = {}
    foreign_bids: dict[str, tuple[float, str]] = {}

    for sub_id, orders in resting_orders_by_subaccount.items():
        sub_norm = str(sub_id or "").strip().lower()
        if own_norm and sub_norm == own_norm:
            continue
        for od in (orders or []):
            if not isinstance(od, dict):
                continue
            coin = str(od.get("coin") or "").strip()
            px = _f(od.get("limitPx", od.get("limit_px", od.get("px"))))
            if not coin or px <= 0.0:
                continue
            s_raw = str(od.get("side") or "").strip().upper()
            if s_raw in {"B", "BUY"}:
                prev = foreign_bids.get(coin)
                if prev is None or px > prev[0]:
                    foreign_bids[coin] = (px, str(sub_id))
            elif s_raw in {"A", "S", "SELL"}:
                prev = foreign_asks.get(coin)
                if prev is None or px < prev[0]:
                    foreign_asks[coin] = (px, str(sub_id))

    allowed: list[Any] = []
    conflicts: list[dict[str, Any]] = []
    for cand in candidate_orders:
        is_dict = isinstance(cand, dict)
        coin = str((cand.get("coin") if is_dict else getattr(cand, "coin", "")) or "").strip()
        side_raw = str((cand.get("side") if is_dict else getattr(cand, "side", "")) or "").strip().lower()
        lpx = _f(cand.get("limit_px", cand.get("limitPx")) if is_dict else getattr(cand, "limit_px", 0.0))
        tol = max(1e-12, 1e-9 * abs(lpx))
        if side_raw in {"buy", "b"} and coin in foreign_asks:
            ask_px, owner = foreign_asks[coin]
            if lpx >= ask_px - tol:
                conflicts.append(
                    {
                        "coin": coin,
                        "side": "buy",
                        "candidate_px": lpx,
                        "conflicting_px": ask_px,
                        "conflicting_subaccount": owner,
                    }
                )
                continue
        elif side_raw in {"sell", "a", "s"} and coin in foreign_bids:
            bid_px, owner = foreign_bids[coin]
            if lpx <= bid_px + tol:
                conflicts.append(
                    {
                        "coin": coin,
                        "side": "sell",
                        "candidate_px": lpx,
                        "conflicting_px": bid_px,
                        "conflicting_subaccount": owner,
                    }
                )
                continue
        allowed.append(cand)
    return allowed, conflicts
