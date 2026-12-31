"""Cross-Sleeve Portfolio Netting (internal delta offsetting across Autopilot sleeves).

Inspired by Neutral Trade's daily batching & netting architecture: when e.g. ``spot_perp_paper``
holds a short ETH perp leg (-$10k) and ``crisis_cta`` opens a long ETH perp leg (+$4k),
internal netting sends only the net -$6k delta to the exchange instead of paying double spread
and taker/maker fees on offsetting legs.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any

from hl_quant.common.io import dict_or_empty, read_json_safe, write_json_atomic
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.domain.strategy_registry import allocator_tick_dirs, analytics_artifact_dirs
from hl_quant.portfolio.shadow_sleeve_exposures import SHADOW_ORTHOGONAL_SLEEVES, read_shadow_sleeve_exposures

EXTERNAL_NON_HL_PREFIXES = ("lighter:", "extended:", "paradex:", "dydx:")


@dataclass(frozen=True, slots=True)
class SleeveOrderIntent:
    """Single sleeve pre-trade order intent submitted to the master netting batch."""

    intent_id: str
    sleeve_id: str
    venue: str
    coin: str
    target_signed_notional_usd: float
    current_signed_notional_usd: float
    delta_usd: float
    urgency: str = "batch_hourly"  # "batch_hourly" | "immediate"
    max_slip_bps: float = 8.0
    tif: str = "Alo"
    ts_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class NettedFillAllocation:
    """Internal-cross + external-residual allocation for one ``(venue, coin)`` batch."""

    batch_id: str
    venue: str
    coin: str
    gross_buy_usd: float
    gross_sell_usd: float
    internal_matched_usd: float
    external_net_delta_usd: float
    exec_px: float
    external_fee_usd: float
    per_sleeve_fills: dict[str, dict[str, float]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def execute_pretrade_netted_batch(
    intents: list[SleeveOrderIntent],
    *,
    mid_prices: dict[str, float] | None = None,
    external_fee_bps: float = 2.5,
    batch_id: str = "",
) -> dict[str, Any]:
    """Cross opposite-side sleeve intents internally at ``mid_px`` (0 bps) and route only net delta externally.

    Accounting invariants (zero double-counting, zero arbitrage gaming):
    - Only intents on the same canonical ``(venue, coin)`` are netted.
    - Internal matched volume ``M = min(gross_buy, gross_sell)`` executes at ``mid_px`` with
      ``0.0`` fee and ``0.0`` slippage.
    - External residual ``|gross_buy - gross_sell|`` incurs ``external_fee_bps``, allocated
      strictly pro-rata to the net-direction (liquidity-demanding) side; offsetting sleeves pay
      ``0.0`` fee and receive their avoided fee as ``netted_saved_usd``.
    """
    fee_rate = max(0.0, _f(external_fee_bps)) / 1e4
    px_map: dict[str, float] = {}
    for k, v in (mid_prices or {}).items():
        cn = _canon_hl_coin(k)
        px_v = _f(v)
        if cn and px_v > 0.0:
            px_map[cn] = px_v

    # Aggregate signed delta per (venue, coin, sleeve)
    grouped: dict[tuple[str, str], dict[str, float]] = {}
    for it in intents:
        venue = str(it.venue or "hypercore").strip().lower() or "hypercore"
        coin = _canon_hl_coin(it.coin)
        sleeve = str(it.sleeve_id or "").strip()
        delta = _f(it.delta_usd)
        if not coin or not sleeve or abs(delta) <= 1e-6:
            continue
        bucket = grouped.setdefault((venue, coin), {})
        bucket[sleeve] = bucket.get(sleeve, 0.0) + delta

    allocations: list[NettedFillAllocation] = []
    tot_gross_vol = 0.0
    tot_internal_matched = 0.0
    tot_external_abs = 0.0
    tot_external_fee = 0.0
    tot_fee_saved = 0.0

    for (venue, coin), s_deltas in sorted(grouped.items()):
        clean = {s: d for s, d in s_deltas.items() if abs(d) > 1e-6}
        if not clean:
            continue
        gross_buy = sum(d for d in clean.values() if d > 0.0)
        gross_sell = sum(-d for d in clean.values() if d < 0.0)
        matched = min(gross_buy, gross_sell)
        net_delta = gross_buy - gross_sell
        ext_abs = abs(net_delta)
        ext_fee = ext_abs * fee_rate
        exec_px = px_map.get(coin, 0.0)

        per_sleeve: dict[str, dict[str, float]] = {}
        for s_id, d in sorted(clean.items()):
            abs_d = abs(d)
            naive_fee = abs_d * fee_rate
            is_dominant = (net_delta > 0.0 and d > 0.0) or (net_delta < 0.0 and d < 0.0)
            if is_dominant and ext_abs > 1e-9:
                dom_total = gross_buy if net_delta > 0.0 else gross_sell
                share = abs_d / max(dom_total, 1e-9)
                s_fee = ext_fee * share
            else:
                s_fee = 0.0
            s_saved = max(0.0, naive_fee - s_fee)
            per_sleeve[s_id] = {
                "filled_usd": round(d, 4),
                "avg_px": round(exec_px, 6),
                "fee_usd": round(s_fee, 6),
                "netted_saved_usd": round(s_saved, 6),
            }

        alloc = NettedFillAllocation(
            batch_id=str(batch_id or f"batch:{venue}:{coin}"),
            venue=venue,
            coin=coin,
            gross_buy_usd=round(gross_buy, 4),
            gross_sell_usd=round(gross_sell, 4),
            internal_matched_usd=round(matched, 4),
            external_net_delta_usd=round(net_delta, 4),
            exec_px=round(exec_px, 6),
            external_fee_usd=round(ext_fee, 6),
            per_sleeve_fills=per_sleeve,
        )
        allocations.append(alloc)
        tot_gross_vol += gross_buy + gross_sell
        tot_internal_matched += matched
        tot_external_abs += ext_abs
        tot_external_fee += ext_fee
        tot_fee_saved += max(0.0, (gross_buy + gross_sell) * fee_rate - ext_fee)

    # 2 * matched is the total bilateral gross volume cancelled (buy + sell legs)
    eff_pct = round(((2.0 * tot_internal_matched) / tot_gross_vol * 100.0), 2) if tot_gross_vol > 1e-9 else 0.0
    return {
        "batch_id": str(batch_id or "batch"),
        "gross_intent_volume_usd": round(tot_gross_vol, 2),
        "internal_matched_one_way_usd": round(tot_internal_matched, 2),
        "internal_cancelled_volume_usd": round(2.0 * tot_internal_matched, 2),
        "external_net_volume_usd": round(tot_external_abs, 2),
        "netting_efficiency_pct": eff_pct,
        "external_fee_usd": round(tot_external_fee, 4),
        "total_fee_saved_usd": round(tot_fee_saved, 4),
        "allocations": [a.to_dict() for a in allocations],
    }


def _f(v: object, default: float = 0.0) -> float:
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def compute_netted_portfolio_targets(
    sleeve_targets_usd: dict[str, dict[str, float]],
    *,
    est_fee_bps: float = 5.0,
) -> dict[str, Any]:
    """Aggregate signed per-coin USD targets across sleeves and compute internal netting savings."""
    canon_targets: dict[str, dict[str, float]] = {}
    all_coins: set[str] = set()
    for sname, cmap in sleeve_targets_usd.items():
        if not isinstance(cmap, dict):
            continue
        s_clean: dict[str, float] = {}
        for raw_c, raw_v in cmap.items():
            cn = _canon_hl_coin(raw_c)
            val = _f(raw_v)
            if cn and abs(val) > 1e-6:
                s_clean[cn] = s_clean.get(cn, 0.0) + val
                all_coins.add(cn)
        if s_clean:
            canon_targets[sname] = s_clean

    per_coin: list[dict[str, Any]] = []
    gross_tot = 0.0
    net_tot = 0.0

    for coin in sorted(all_coins):
        by_sleeve: dict[str, float] = {}
        gross_c = 0.0
        net_c = 0.0
        for sname, cmap in canon_targets.items():
            val = _f(cmap.get(coin))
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
        "netted_notional_usd": round(offset_tot, 2),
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
    cur_map: dict[str, float] = {}
    for k, v in (current_positions_by_coin or {}).items():
        cn = _canon_hl_coin(k)
        if cn:
            cur_map[cn] = cur_map.get(cn, 0.0) + _f(v)
    canon_targets: dict[str, dict[str, float]] = {}
    all_coins: set[str] = set(cur_map.keys())
    for sname, cmap in sleeve_targets_by_coin.items():
        if not isinstance(cmap, dict):
            continue
        s_clean: dict[str, float] = {}
        for raw_c, raw_v in cmap.items():
            cn = _canon_hl_coin(raw_c)
            val = _f(raw_v)
            if cn and abs(val) > 1e-6:
                s_clean[cn] = s_clean.get(cn, 0.0) + val
                all_coins.add(cn)
        if s_clean:
            canon_targets[sname] = s_clean

    netted_orders: list[dict[str, Any]] = []
    net_targets_by_coin: dict[str, float] = {}
    gross_target_tot = 0.0
    net_target_tot = 0.0
    total_net_order_usd = 0.0

    for coin in sorted(all_coins):
        gross_c = 0.0
        net_c = 0.0
        for cmap in canon_targets.values():
            val = _f(cmap.get(coin))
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
        "netted_notional_usd": round(offset_tot, 2),
        "total_net_order_usd": round(total_net_order_usd, 2),
        "netting_efficiency_pct": eff_pct,
        "netting_cost_savings_bps": savings_bps,
        "estimated_fee_savings_usd": fee_savings_usd,
    }


_KILO_HL_COINS: dict[str, str] = {
    "KPEPE": "kPEPE",
    "KBONK": "kBONK",
    "KSHIB": "kSHIB",
    "KFLOKI": "kFLOKI",
    "KLUNC": "kLUNC",
    "KNEIRO": "kNEIRO",
    "KDOGS": "kDOGS",
}


def _canon_hl_coin(raw: object) -> str:
    """Normalize HyperCore ticker while preserving kilo prefixes (``kPEPE``) & HIP-3 dex prefixes (``xyz:NVDA``)."""
    s = str(raw or "").strip()
    if not s:
        return ""
    dex_prefix = ""
    if ":" in s:
        dex_raw, sym_raw = s.split(":", 1)
        dex_prefix = dex_raw.strip().lower()
        s = sym_raw.strip()
        if not s:
            return ""
    for suffix in ("-PERP", "_PERP", "/USDC", "/USD", "-USDC", "-USD"):
        if s.upper().endswith(suffix) and len(s) > len(suffix):
            s = s[: -len(suffix)].strip()
            break
    if len(s) >= 2 and s[0] == "k" and s[1:].isupper():
        base = s
    else:
        up = s.upper()
        base = _KILO_HL_COINS.get(up, up)
    return f"{dex_prefix}:{base}" if dex_prefix else base


def risk_underlying(raw: object) -> str:
    return _canon_hl_coin(str(raw or "").rsplit(":", 1)[-1])


def extract_sleeve_exposures_per_usd(
    data_root: Path,
    *,
    cta_state: dict[str, Any] | None = None,
    include_hedges: bool = False,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Extract signed per-coin USD exposure per $1 of sleeve equity + intra-sleeve offset ratios.

    With include_hedges, measure directional risk after matching external and spot legs.
    Returns ``(net_per_usd_by_sleeve, intra_offset_per_usd_by_sleeve)`` across all active HyperCore sleeves.
    """
    # Directional budgets aggregate the underlying across builders. Execution
    # netting must retain the exact venue-qualified contract on every leg.
    symbol = risk_underlying if include_hedges else _canon_hl_coin
    net_per_usd: dict[str, dict[str, float]] = {}

    # 1. Crisis-CTA signed weights (already per $1 of CTA sleeve allocation)
    cta_w = (cta_state.get("weights") or {}) if isinstance(cta_state, dict) else {}
    if isinstance(cta_w, dict):
        cta_map: dict[str, float] = {}
        for c, w in cta_w.items():
            cn = symbol(c)
            wv = _f(w)
            if abs(wv) > 1e-6 and cn:
                cta_map[cn] = cta_map.get(cn, 0.0) + wv
        cta_clean = {c: v for c, v in cta_map.items() if abs(v) > 1e-6}
        if cta_clean:
            net_per_usd["crisis_cta"] = cta_clean

    child_net, child_intra = _child_sleeve_exposures(data_root, include_hedges=include_hedges)
    net_per_usd.update((sleeve, dict(coins)) for sleeve, coins in child_net.items()); net_per_usd.update(read_shadow_sleeve_exposures(data_root, canon_coin=symbol, include_hedges=include_hedges))
    intra_per_usd = {sleeve: dict(coins) for sleeve, coins in child_intra.items()}
    return net_per_usd, intra_per_usd


# Every basket of the xsec engine writes the same position format, the promoted pool included.
_XS_EXPOSURE_SLEEVES = tuple(analytics_artifact_dirs("xsec").items())
# Every checkpoint ``_read_child_sleeve_exposures`` reads; the cache is checked against their stat.
_CHILD_EXPOSURE_FOLDERS = (
    "hl_spot_perp_paper",
    "hl_cross_dex_paper",
    "hl_cex_dex_paper",
    "hl_stat_arb_paper",
    "hl_micro_alpha_paper",
    "hl_hip3_paper",
    *(folder for _, folder in _XS_EXPOSURE_SLEEVES),
)
_FROZEN_EXPOSURES: ContextVar[tuple[Path, dict[bool, Any]] | None] = ContextVar("_frozen_exposures", default=None)


def measured_sleeves() -> frozenset[str]:
    """Allocator sleeves whose coin legs :func:`extract_sleeve_exposures_per_usd` reads. Any other is unknown, not flat."""
    books = (sleeve for sleeve, folder in allocator_tick_dirs().items() if folder in _CHILD_EXPOSURE_FOLDERS)
    return frozenset((*books, *SHADOW_ORTHOGONAL_SLEEVES, "crisis_cta"))


@contextmanager
def frozen_exposure_cache(root: Path) -> Iterator[None]:
    """Read child-sleeve exposures under ``root`` once per hedge mode while the block runs.

    Only for an input snapshot nothing writes to, such as the frozen copy of the child books that
    every virtual portfolio's tick reads several times (``autopilot/portfolios/runner.py``). Each entry is still checked against the files' stat.
    """
    token = _FROZEN_EXPOSURES.set((Path(root), {}))
    try:
        yield
    finally:
        _FROZEN_EXPOSURES.reset(token)


def _child_state_signature(data_root: Path) -> tuple[Any, ...]:
    signature: list[Any] = []
    for folder in _CHILD_EXPOSURE_FOLDERS:
        try:
            st = (data_root / folder / "state.json").stat()
        except OSError:
            signature.append(None)
            continue
        signature.append((st.st_dev, st.st_ino, st.st_mode, st.st_size, st.st_mtime_ns))
    return tuple(signature)


def _child_sleeve_exposures(
    data_root: Path, *, include_hedges: bool
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Callers copy the result: a cached entry is shared by every read in the scope."""
    scope = _FROZEN_EXPOSURES.get()
    if scope is None or Path(data_root) != scope[0]:
        return _read_child_sleeve_exposures(data_root, include_hedges=include_hedges)
    signature = _child_state_signature(data_root)
    cached = scope[1].get(include_hedges)
    if cached is not None and cached[0] == signature:
        return cached[1]
    result = _read_child_sleeve_exposures(data_root, include_hedges=include_hedges)
    if _child_state_signature(data_root) == signature:
        scope[1][include_hedges] = (signature, result)
    return result


def _read_child_sleeve_exposures(
    data_root: Path, *, include_hedges: bool
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Per-$1 exposures of the child sleeves, read from their ``state.json`` checkpoints."""
    symbol = risk_underlying if include_hedges else _canon_hl_coin
    net_per_usd: dict[str, dict[str, float]] = {}
    intra_per_usd: dict[str, dict[str, float]] = {}

    # 2. Spot+Perp perp legs on HyperCore (forward carry = short perp, reverse carry = long perp)
    sp_st = read_json_safe(data_root / "hl_spot_perp_paper" / "state.json")
    if isinstance(sp_st, dict) and _f(sp_st.get("equity_usd")) > 0.0:
        inv_eq = 1.0 / _f(sp_st.get("equity_usd"))
        sp_map: dict[str, float] = {}
        for base, p in (sp_st.get("positions") or {}).items():
            if isinstance(p, dict):
                ntl = abs(
                    _f(
                        p.get("perp_notional_usd"),
                        _f(p.get("notional_usd"), _f(p.get("leg_notional_usd"))),
                    )
                ) * inv_eq
                perp_sign = 1.0 if str(p.get("direction") or "").strip().lower() == "reverse" else -1.0
                cn = symbol(p.get("base_symbol") or p.get("coin") or base)
                if include_hedges:
                    ntl -= abs(_f(p.get("spot_notional_usd"), ntl / inv_eq)) * inv_eq
                if abs(ntl) > 1e-9 and cn:
                    sp_map[cn] = sp_map.get(cn, 0.0) + perp_sign * ntl
        if sp_map:
            net_per_usd["spot_perp_paper"] = sp_map

    # 3. Cross-DEX HL legs
    cd_st = read_json_safe(data_root / "hl_cross_dex_paper" / "state.json")
    if isinstance(cd_st, dict) and _f(cd_st.get("equity_usd")) > 0.0:
        inv_eq = 1.0 / _f(cd_st.get("equity_usd"))
        cd_map: dict[str, float] = {}
        for coin, p in (cd_st.get("positions") or {}).items():
            if isinstance(p, dict):
                dir_low = str(p.get("direction") or "").lower().replace("_", " ")
                hl_sign = _f(p.get("hl_sign"), 1.0 if "long hl" in dir_low else -1.0)
                ntl = abs(_f(p.get("hl_notional_usd"), _f(p.get("leg_notional_usd")))) * inv_eq
                cn = symbol(p.get("coin") or p.get("base_symbol") or coin)
                if include_hedges:
                    ntl -= abs(_f(p.get("other_notional_usd"), ntl / inv_eq)) * inv_eq
                if abs(ntl) > 1e-9 and cn:
                    cd_map[cn] = cd_map.get(cn, 0.0) + hl_sign * ntl
        if cd_map:
            net_per_usd["cross_dex_paper"] = cd_map

    # 4. CEX x DEX HL legs
    cxd_st = read_json_safe(data_root / "hl_cex_dex_paper" / "state.json")
    if isinstance(cxd_st, dict) and _f(cxd_st.get("equity_usd")) > 0.0:
        inv_eq = 1.0 / _f(cxd_st.get("equity_usd"))
        cxd_map: dict[str, float] = {}
        for coin, p in (cxd_st.get("positions") or {}).items():
            if isinstance(p, dict):
                dir_low = str(p.get("direction") or "").lower().replace("_", " ")
                hl_sign = _f(p.get("hl_sign"), 1.0 if "long hl" in dir_low else -1.0)
                ntl = abs(_f(p.get("hl_notional_usd"), _f(p.get("leg_notional_usd")))) * inv_eq
                cn = symbol(p.get("coin") or p.get("base_symbol") or coin)
                if include_hedges:
                    ntl -= abs(_f(p.get("cex_notional_usd"), ntl / inv_eq)) * inv_eq
                if abs(ntl) > 1e-9 and cn:
                    cxd_map[cn] = cxd_map.get(cn, 0.0) + hl_sign * ntl
        if cxd_map:
            net_per_usd["cex_dex_paper"] = cxd_map

    # 5. Stat-Arb Pairs (both legs on HyperCore; track intra-sleeve offsets)
    sa_st = read_json_safe(data_root / "hl_stat_arb_paper" / "state.json")
    if isinstance(sa_st, dict) and _f(sa_st.get("equity_usd")) > 0.0:
        inv_eq = 1.0 / _f(sa_st.get("equity_usd"))
        sa_raw: dict[str, float] = {}
        sa_gross: dict[str, float] = {}
        for p in (sa_st.get("positions") or {}).values():
            if not isinstance(p, dict):
                continue
            coin_a = symbol(p.get("coin_a"))
            coin_b = symbol(p.get("coin_b"))
            sign_a = _f(p.get("sign_a"), 1.0)
            ntl_a = abs(_f(p.get("notional_a_usd"))) * inv_eq
            ntl_b = abs(_f(p.get("notional_b_usd"))) * inv_eq
            if coin_a and ntl_a > 1e-9:
                sa_raw[coin_a] = sa_raw.get(coin_a, 0.0) + sign_a * ntl_a
                sa_gross[coin_a] = sa_gross.get(coin_a, 0.0) + ntl_a
            if coin_b and ntl_b > 1e-9:
                sa_raw[coin_b] = sa_raw.get(coin_b, 0.0) - sign_a * ntl_b
                sa_gross[coin_b] = sa_gross.get(coin_b, 0.0) + ntl_b
        sa_intra = {c: g_val - abs(sa_raw.get(c, 0.0)) for c, g_val in sa_gross.items() if g_val - abs(sa_raw.get(c, 0.0)) > 1e-9}
        if sa_intra:
            intra_per_usd["stat_arb_paper"] = sa_intra
        sa_clean = {c: v for c, v in sa_raw.items() if abs(v) > 1e-9}
        if sa_clean:
            net_per_usd["stat_arb_paper"] = sa_clean

    # 6. Micro-Alpha Paper (filled active positions + settlement positions; skip resting unfilled ALO limits)
    ma_st = read_json_safe(data_root / "hl_micro_alpha_paper" / "state.json")
    if isinstance(ma_st, dict) and _f(ma_st.get("equity_usd")) > 0.0:
        inv_eq = 1.0 / _f(ma_st.get("equity_usd"))
        ma_raw: dict[str, float] = {}
        ma_gross: dict[str, float] = {}
        for book_key in ("positions", "settlement_positions"):
            book = ma_st.get(book_key)
            if not isinstance(book, dict):
                continue
            for key, p in book.items():
                if not isinstance(p, dict):
                    continue
                if str(p.get("status") or "").strip().lower() == "resting_alo":
                    continue
                cn = symbol(p.get("coin") or p.get("symbol") or key)
                ntl = abs(_f(p.get("notional_usd"))) * inv_eq
                if not cn or ntl <= 1e-9:
                    continue
                side = str(p.get("side") or "").strip().lower()
                sgn = -1.0 if side in {"short", "sell", "s"} else 1.0
                ma_raw[cn] = ma_raw.get(cn, 0.0) + sgn * ntl
                ma_gross[cn] = ma_gross.get(cn, 0.0) + ntl
                if bool(p.get("beta_hedged", False)):
                    h_cn = symbol(p.get("hedge_coin") or ("ETH" if cn == "BTC" else "BTC"))
                    h_ntl = abs(_f(p.get("hedge_notional_usd"))) * inv_eq
                    if h_cn and h_ntl > 1e-9:
                        ma_raw[h_cn] = ma_raw.get(h_cn, 0.0) - sgn * h_ntl
                        ma_gross[h_cn] = ma_gross.get(h_cn, 0.0) + h_ntl
        ma_intra = {c: g_val - abs(ma_raw.get(c, 0.0)) for c, g_val in ma_gross.items() if g_val - abs(ma_raw.get(c, 0.0)) > 1e-9}
        if ma_intra:
            intra_per_usd["micro_alpha_paper"] = ma_intra
        ma_clean = {c: v for c, v in ma_raw.items() if abs(v) > 1e-9}
        if ma_clean:
            net_per_usd["micro_alpha_paper"] = ma_clean

    # 7. HIP-3 Cross-Builder Paper (signed legs per builder contract, e.g. xyz:NVDA / flx:NVDA)
    h3_st = read_json_safe(data_root / "hl_hip3_paper" / "state.json")
    if isinstance(h3_st, dict) and _f(h3_st.get("equity_usd")) > 0.0:
        inv_eq = 1.0 / _f(h3_st.get("equity_usd"))
        h3_raw: dict[str, float] = {}
        for p in (h3_st.get("positions") or {}).values():
            if not isinstance(p, dict):
                continue
            raw_s_sym = str(p.get("short_symbol") or "").strip()
            raw_l_sym = str(p.get("long_symbol") or "").strip()
            # Exclude external non-HyperCore DEX legs from HyperCore internal netting exposure
            s_sym = "" if not include_hedges and raw_s_sym.lower().startswith(EXTERNAL_NON_HL_PREFIXES) else symbol(raw_s_sym)
            l_sym = "" if not include_hedges and raw_l_sym.lower().startswith(EXTERNAL_NON_HL_PREFIXES) else symbol(raw_l_sym)
            s_ntl = abs(_f(p.get("short_notional_usd"), _f(p.get("leg_notional_usd"), _f(p.get("notional_usd"))))) * inv_eq
            l_ntl = abs(_f(p.get("long_notional_usd"), _f(p.get("leg_notional_usd"), _f(p.get("notional_usd"))))) * inv_eq
            if s_sym and s_ntl > 1e-9:
                h3_raw[s_sym] = h3_raw.get(s_sym, 0.0) - s_ntl
            if l_sym and l_ntl > 1e-9:
                h3_raw[l_sym] = h3_raw.get(l_sym, 0.0) + l_ntl
        h3_clean = {c: v for c, v in h3_raw.items() if abs(v) > 1e-9}
        if h3_clean:
            net_per_usd["hip3_paper"] = h3_clean

    # 8. Ultra-Liquid Cross-Sectional Alpha & Funding-Shock Paper sleeves (signed HyperCore perp baskets)
    for xs_sid, xs_folder in _XS_EXPOSURE_SLEEVES:
        xs_st = read_json_safe(data_root / xs_folder / "state.json")
        if isinstance(xs_st, dict) and _f(xs_st.get("equity_usd")) > 0.0:
            inv_eq = 1.0 / _f(xs_st.get("equity_usd"))
            xs_raw: dict[str, float] = {}
            for key, p in (xs_st.get("positions") or {}).items():
                if not isinstance(p, dict):
                    continue
                cn = symbol(p.get("coin") or key)
                if not cn:
                    continue
                if p.get("signed_notional_usd") is not None:
                    signed_ntl = _f(p.get("signed_notional_usd"))
                else:
                    side = str(p.get("side") or "").strip().lower()
                    sgn = -1.0 if side in {"short", "sell", "s"} else 1.0
                    signed_ntl = sgn * abs(_f(p.get("notional_usd")))
                exp_u = signed_ntl * inv_eq
                if abs(exp_u) > 1e-9:
                    xs_raw[cn] = xs_raw.get(cn, 0.0) + exp_u
            xs_clean = {c: v for c, v in xs_raw.items() if abs(v) > 1e-9}
            if xs_clean:
                net_per_usd[xs_sid] = xs_clean

    return net_per_usd, intra_per_usd


def compute_rebalance_flow_netting(
    data_root: Path,
    *,
    prev_alloc_usd: dict[str, float],
    target_alloc_usd: dict[str, float],
    cta_state: dict[str, Any] | None = None,
    prev_cta_state: dict[str, Any] | None = None,
    est_fee_bps: float = 5.0,
) -> dict[str, Any]:
    """Compute signed per-coin rebalance flow deltas across sleeves and internal netting fee savings.

    Only current rebalance flows (``target_exposure - current_exposure``) are netted so unrelated
    prior-holdings overlap never artificially discounts rebalance fees.
    """
    net_per_usd, _ = extract_sleeve_exposures_per_usd(data_root, cta_state=cta_state)
    sleeve_flows: dict[str, dict[str, float]] = {}

    all_sleeves = sorted(set(prev_alloc_usd.keys()) | set(target_alloc_usd.keys()))
    for sname in all_sleeves:
        if sname in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack"):
            continue
        prev_a = max(0.0, _f(prev_alloc_usd.get(sname)))
        tgt_a = max(0.0, _f(target_alloc_usd.get(sname)))
        if sname == "crisis_cta":
            cur_w = (prev_cta_state.get("weights") or {}) if isinstance(prev_cta_state, dict) else {}
            new_w = (cta_state.get("weights") or {}) if isinstance(cta_state, dict) else {}
            coins_cta = {_canon_hl_coin(c) for c in set(cur_w) | set(new_w) if _canon_hl_coin(c)}
            cur_map: dict[str, float] = {}
            for c, w in cur_w.items():
                cn = _canon_hl_coin(c)
                if cn:
                    cur_map[cn] = cur_map.get(cn, 0.0) + prev_a * _f(w)
            new_map: dict[str, float] = {}
            for c, w in new_w.items():
                cn = _canon_hl_coin(c)
                if cn:
                    new_map[cn] = new_map.get(cn, 0.0) + tgt_a * _f(w)
            cta_flow = {
                cn: round(new_map.get(cn, 0.0) - cur_map.get(cn, 0.0), 2)
                for cn in coins_cta
                if abs(new_map.get(cn, 0.0) - cur_map.get(cn, 0.0)) > 1e-2
            }
            if cta_flow:
                sleeve_flows["crisis_cta"] = cta_flow
            continue

        delta_alloc = tgt_a - prev_a
        if abs(delta_alloc) <= 1e-2:
            continue
        per_usd = net_per_usd.get(sname) or {}
        if not per_usd:
            continue
        s_flow = {
            cn: round(exp_u * delta_alloc, 2)
            for cn, exp_u in per_usd.items()
            if abs(exp_u * delta_alloc) > 1e-2
        }
        if s_flow:
            sleeve_flows[sname] = s_flow

    rep = compute_netted_portfolio_targets(sleeve_flows, est_fee_bps=est_fee_bps)
    matched_one_way = round(0.5 * _f(rep.get("netted_offset_usd")), 2)
    one_way_savings = round(matched_one_way * (max(0.0, est_fee_bps) / 1e4), 4)
    net_delta_vector = {
        str(r["coin"]): round(_f(r.get("net_notional_usd")), 2)
        for r in (rep.get("per_coin") or [])
        if abs(_f(r.get("net_notional_usd"))) > 1e-6
    }
    return {
        "gross_flow_notional_usd": rep["gross_order_notional_usd"],
        "net_flow_notional_usd": rep["net_order_notional_usd"],
        "netted_offset_usd": rep["netted_offset_usd"],
        "netted_notional_usd": rep["netted_offset_usd"],
        "matched_one_way_notional_usd": matched_one_way,
        "matched_internal_volume_usd": matched_one_way,
        "net_delta_vector": net_delta_vector,
        "netting_efficiency_pct": rep["netting_efficiency_pct"],
        "estimated_fee_savings_usd": one_way_savings,
        "gross_fee_savings_usd": rep["estimated_fee_savings_usd"],
        "participating_sleeves": sorted(sleeve_flows.keys()),
        "per_coin": rep["per_coin"],
    }


def build_autopilot_netting_snapshot(
    data_root: Path,
    autopilot_state: dict[str, Any],
    *,
    state_dir: Path | None = None,
    now_ms: int | None = None,
    est_fee_bps: float = 5.0,
    rebalance_flow_netting: dict[str, Any] | None = None,
    tier0_apr_pct: float = 5.5,
    avg_perp_leverage: float = 2.5,
    overlay_alloc_usd: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Share sleeve inputs, but read and publish targets only in the portfolio's own ledger."""
    snap_path = (state_dir or portfolio_store(data_root).root) / "netting_snapshot.json"
    prev_snap = read_json_safe(snap_path) or {}
    prev_sleeve_targets_raw = (
        dict_or_empty(prev_snap.get("sleeve_targets_usd"))
    )
    prev_sleeve_targets: dict[str, dict[str, float]] = {}
    for ps_name, ps_map in prev_sleeve_targets_raw.items():
        if not isinstance(ps_map, dict):
            continue
        cleaned_ps = {_canon_hl_coin(k): _f(v) for k, v in ps_map.items() if _canon_hl_coin(k) and abs(_f(v)) > 1e-6}
        if cleaned_ps:
            prev_sleeve_targets[str(ps_name)] = cleaned_ps

    alloc = autopilot_state.get("sleeve_allocations_usd") or {}
    overlay_map = overlay_alloc_usd if isinstance(overlay_alloc_usd, dict) else {}
    cta_state = dict_or_empty(autopilot_state.get("cta_state"))
    net_per_usd, intra_per_usd = extract_sleeve_exposures_per_usd(data_root, cta_state=cta_state)

    sleeve_targets: dict[str, dict[str, float]] = {}
    intra_offset_by_coin: dict[str, float] = {}
    for sname, per_usd in net_per_usd.items():
        s_alloc = max(0.0, _f(alloc.get(sname))) + max(0.0, _f(overlay_map.get(sname)))
        if s_alloc <= 0.0:
            continue
        scaled = {c: round(v * s_alloc, 2) for c, v in per_usd.items() if abs(v * s_alloc) > 1e-2}
        if scaled:
            sleeve_targets[sname] = scaled
    for sname, i_map in intra_per_usd.items():
        s_alloc = max(0.0, _f(alloc.get(sname))) + max(0.0, _f(overlay_map.get(sname)))
        if s_alloc <= 0.0:
            continue
        for c, i_ratio in i_map.items():
            off_usd = round(i_ratio * s_alloc, 2)
            if off_usd > 1e-2:
                intra_offset_by_coin[c] = round(intra_offset_by_coin.get(c, 0.0) + off_usd, 2)

    report = compute_netted_portfolio_targets(sleeve_targets, est_fee_bps=est_fee_bps)
    if intra_offset_by_coin:
        extra_off = sum(intra_offset_by_coin.values())
        by_c_row = {str(r["coin"]): r for r in report["per_coin"]}
        intra_cancelled: dict[str, float] = {}
        for c, off_v in intra_offset_by_coin.items():
            if c in by_c_row:
                by_c_row[c]["gross_notional_usd"] = round(float(by_c_row[c]["gross_notional_usd"]) + off_v, 2)
                by_c_row[c]["netted_offset_usd"] = round(float(by_c_row[c]["netted_offset_usd"]) + off_v, 2)
            else:
                intra_cancelled[c] = round(off_v, 2)
        if intra_cancelled:
            report["intra_sleeve_cancelled_coins"] = intra_cancelled
        report["per_coin"].sort(key=lambda r: (-r["netted_offset_usd"], -r["gross_notional_usd"]))
        gross_tot = round(report["gross_order_notional_usd"] + extra_off, 2)
        offset_tot = round(report["netted_offset_usd"] + extra_off, 2)
        report["gross_order_notional_usd"] = gross_tot
        report["netted_offset_usd"] = offset_tot
        report["netting_efficiency_pct"] = round((offset_tot / gross_tot * 100.0), 2) if gross_tot > 0.0 else 0.0
        report["estimated_fee_savings_usd"] = round(offset_tot * (max(0.0, est_fee_bps) / 1e4), 4)
        report["intra_sleeve_offset_usd"] = round(extra_off, 2)
    report["netted_notional_usd"] = report["netted_offset_usd"]
    report["matched_internal_volume_usd"] = round(0.5 * _f(report.get("netted_offset_usd")), 2)
    report["net_delta_vector"] = {
        str(r["coin"]): round(_f(r.get("net_notional_usd")), 2)
        for r in (report.get("per_coin") or [])
        if abs(_f(r.get("net_notional_usd"))) > 1e-6
    }
    # Pre-trade master order netting strictly on executable per-sleeve order deltas (cur - prev holdings)
    # above HyperCore's $10 minimum order notional so passive MTM drift never reports phantom trade savings.
    order_deltas_by_sleeve: dict[str, dict[str, float]] = {}
    all_target_sleeves = sorted(set(prev_sleeve_targets) | set(sleeve_targets))
    for sname in all_target_sleeves:
        p_map = prev_sleeve_targets.get(sname) or {}
        c_map = sleeve_targets.get(sname) or {}
        s_deltas: dict[str, float] = {}
        for cn in sorted(set(p_map) | set(c_map)):
            d_usd = round(_f(c_map.get(cn)) - _f(p_map.get(cn)), 2)
            if abs(d_usd) >= 10.0:
                s_deltas[cn] = d_usd
        if s_deltas:
            order_deltas_by_sleeve[sname] = s_deltas
    pretrade_plan = compute_pretrade_net_deltas(
        order_deltas_by_sleeve,
        current_positions_by_coin=None,
        est_fee_bps=est_fee_bps,
    )
    report["sleeve_targets_usd"] = sleeve_targets
    report["pretrade_net_deltas"] = pretrade_plan
    report["pretrade_netting_efficiency_pct"] = pretrade_plan["netting_efficiency_pct"]
    report["pretrade_estimated_fee_savings_usd"] = pretrade_plan["estimated_fee_savings_usd"]
    xs_mc_st = read_json_safe(data_root / "hl_xs_meta_combiner" / "state.json")
    if isinstance(xs_mc_st, dict) and _f(xs_mc_st.get("ts_ms")) > 0.0:
        mc_ts_ms = int(_f(xs_mc_st.get("ts_ms")))
        is_fresh_mc = now_ms is None or abs(int(now_ms) - mc_ts_ms) <= 24 * 3_600_000
        if is_fresh_mc:
            mc_eff = _f(xs_mc_st.get("pretrade_netting_efficiency_pct"))
            mc_sav = _f(xs_mc_st.get("fee_savings_usd"))
            report["xs_meta_combiner_netting"] = {
                "ts_ms": mc_ts_ms,
                "pretrade_netting_efficiency_pct": round(mc_eff, 2),
                "gross_flow_usd": round(_f(xs_mc_st.get("gross_flow_usd")), 2),
                "net_flow_usd": round(_f(xs_mc_st.get("net_flow_usd")), 2),
                "internal_matched_one_way_usd": round(_f(xs_mc_st.get("internal_matched_one_way_usd")), 2),
                "fee_savings_usd": round(mc_sav, 4),
                "cum_fee_savings_usd": round(_f(xs_mc_st.get("cum_fee_savings_usd")), 4),
            }
            # The combiner's savings stay apart: they are in the books' own dollars and cover the same XS
            # orders the pre-trade estimate above already nets.
            if _f(xs_mc_st.get("gross_flow_usd")) > 0.0:
                report["pretrade_netting_efficiency_pct"] = round(
                    max(_f(report.get("pretrade_netting_efficiency_pct")), mc_eff),
                    2,
                )
    # Standing cross-sleeve margin netting economics on unified HyperCore cross-margin:
    # Separate accounts lock (A + B) / L while unified cross-margin locks |A - B| / L,
    # releasing 2 * min(A, B) / L == netted_offset_usd / L (both offsetting legs' margin!).
    eff_lev = max(1.0, _f(avg_perp_leverage, 2.5))
    standing_freed_margin_usd = round(_f(report.get("netted_offset_usd")) / eff_lev, 2)
    nav_base = max(
        _f(autopilot_state.get("gross_equity_usd"), _f(autopilot_state.get("equity_usd"), 0.0)),
        sum(max(0.0, _f(v)) for v in alloc.values()),
        1.0,
    )
    t0_rate = max(0.0, _f(tier0_apr_pct, 5.5))
    standing_recycle_yr_usd = round(standing_freed_margin_usd * (t0_rate / 100.0), 2)
    report["standing_freed_margin_usd"] = standing_freed_margin_usd
    report["standing_margin_recycle_apr_usd_yr"] = standing_recycle_yr_usd
    report["standing_margin_recycle_apr_pct"] = round((standing_recycle_yr_usd / nav_base) * 100.0, 4)
    if isinstance(rebalance_flow_netting, dict):
        report["rebalance_flow_netting"] = rebalance_flow_netting
        report["rebalance_flow_matched_internal_volume_usd"] = round(
            _f(
                rebalance_flow_netting.get("matched_internal_volume_usd"),
                _f(rebalance_flow_netting.get("matched_one_way_notional_usd")),
            ),
            2,
        )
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
    write_json_atomic(snap_path, report)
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
