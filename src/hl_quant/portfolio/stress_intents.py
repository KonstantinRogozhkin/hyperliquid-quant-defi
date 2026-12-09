"""Stress-alpha TargetIntent translator for liquidation/funding microstructure & HyperEVM DeFi arb.

Pure stdlib translator converting already-computed read-only snapshots
(``hl_liq_funding_alpha/snapshot.json`` and ``hl_hyperevm_defi/snapshot.json``)
into strictly risk-capped :class:`~hl_quant.domain.contracts.TargetIntent` objects
for :class:`~hl_quant.portfolio.optimizer.UnifiedPortfolioOptimizer`.

Strictly ADR-003 compliant: zero network, zero SQLite, zero execution adapters.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
from typing import Any

from hl_quant.domain.contracts import TargetIntent
from hl_quant.domain.instruments import canonicalize_coin

__all__ = [
    "DEFAULT_SHADOW_BLACKLIST",
    "StressAlphaIntentBundle",
    "build_stress_alpha_intents_from_snapshots",
    "load_stress_alpha_intents",
]

DEFAULT_SHADOW_BLACKLIST: frozenset[str] = frozenset(
    {"WLFI", "TRUMP", "FARTCOIN", "PUMP", "MELANIA", "LIT"}
)

_MIN_SETTLEMENTS, _MIN_MICRO_OI_USD, _MIN_NET_CAPTURE_5M_BPS = 5, 5_000_000.0, 10.0
_MICRO_PER_COIN_W, _MICRO_TOTAL_W, _MICRO_MAX_ALPHA_BPS = 0.025, 0.05, 25.0
_MIN_CLUSTER_0_2_USD, _MIN_CLUSTER_ASYM = 1_500_000.0, 2.0
_CLUSTER_TOTAL_W, _CLUSTER_MAX_ALPHA_BPS = 0.02, 15.0
_MIN_STABLE_NET_BPS, _MIN_STABLE_DEPTH_USD = 3.0, 5_000_000.0
_MIN_LST_NET_BPS, _MIN_LST_TVL_USD = 3.0, 500_000.0
_DEFI_PER_OPP_W, _DEFI_TOTAL_W, _DEFI_MAX_ALPHA_BPS = 0.025, 0.05, 25.0


def _finite(val: object, default: float = 0.0) -> float:
    if isinstance(val, bool) or type(val).__name__ in ("bool", "bool_"):
        return default
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _int_safe(val: object, default: int = 0) -> int:
    try:
        return int(_finite(val, float(default)))
    except (TypeError, ValueError, OverflowError):
        return default


def _make_intent(
    strategy_id: str,
    symbol: str,
    side: str,
    alpha_bps: float,
    horizon_hours: float,
    budget_usd: float,
    confidence: float,
    urgency: str,
    max_slip_bps: float,
    ts_ms: int,
) -> TargetIntent:
    b = round(max(0.0, budget_usd), 2)
    return TargetIntent(
        strategy_id=strategy_id,
        symbol=symbol,
        side=side,
        alpha_bps=round(alpha_bps, 4),
        horizon_hours=horizon_hours,
        risk_budget_usd=b,
        target_signed_notional_usd=(b if side == "long" else -b),
        confidence=round(min(1.0, max(0.0, confidence)), 4),
        urgency=urgency,
        max_slip_bps=round(max(0.0, max_slip_bps), 2),
        ts_ms=ts_ms,
    )


def _scale_intent_group(intents: list[TargetIntent], max_notional_usd: float) -> list[TargetIntent]:
    """Proportionally cap ``intents`` so ``sum(|target_signed_notional_usd|) <= max_notional_usd``."""
    cap = max(0.0, float(max_notional_usd))
    if not intents or cap <= 0.0:
        return []
    gross = sum(abs(i.target_signed_notional_usd) for i in intents)
    if gross <= cap + 1e-9:
        return intents
    scale = cap / gross
    out: list[TargetIntent] = []
    for item in intents:
        ntl = round(item.target_signed_notional_usd * scale, 2)
        if abs(ntl) <= 0.0:
            continue
        budget = round(min(item.risk_budget_usd * scale, abs(ntl)), 2)
        out.append(replace(item, risk_budget_usd=budget, target_signed_notional_usd=ntl))
    return out


def _parse_stable_symbol_side(row: Mapping[str, Any]) -> tuple[str, str]:
    direction = str(row.get("direction") or "").strip()
    if "->" in direction:
        lhs_raw, rhs_raw = direction.split("->", 1)
        lhs, rhs = canonicalize_coin(lhs_raw), canonicalize_coin(rhs_raw)
        if lhs == "USDC" and rhs:
            return rhs, "long"
        if rhs == "USDC" and lhs:
            return lhs, "short"
        if rhs:
            return rhs, "long"
    return "USDT0", "long"


@dataclass(frozen=True, slots=True)
class StressAlphaIntentBundle:
    """Structured summary of risk-capped stress-alpha intents for portfolio optimization."""

    intents: list[TargetIntent]
    liq_funding_count: int
    defi_arb_count: int
    total_notional_usd: float
    expected_weighted_alpha_bps: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "intents": [asdict(i) for i in self.intents],
            "liq_funding_count": self.liq_funding_count,
            "defi_arb_count": self.defi_arb_count,
            "total_notional_usd": self.total_notional_usd,
            "expected_weighted_alpha_bps": self.expected_weighted_alpha_bps,
        }


def _is_blacklisted_coin(coin: str, blacklist: frozenset[str]) -> bool:
    c = str(coin or "").strip().upper()
    if not c:
        return False
    base = c.split(":", 1)[-1]
    return c in blacklist or base in blacklist


def _extract_funding_micro_intents(
    liq_snap: Mapping[str, Any],
    *,
    equity_usd: float,
    ts_ms: int,
    blacklist: frozenset[str] = DEFAULT_SHADOW_BLACKLIST,
) -> list[TargetIntent]:
    rows = liq_snap.get("funding_micro")
    if not isinstance(rows, list):
        rows = liq_snap.get("hourly_funding_micro")
    if not isinstance(rows, list):
        return []
    per_coin_cap = equity_usd * _MICRO_PER_COIN_W
    out: list[TargetIntent] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        coin = canonicalize_coin(str(row.get("coin") or ""))
        settlements = _int_safe(row.get("settlements_measured"), 0)
        oi_usd = _finite(row.get("open_interest_usd"), 0.0)
        net_5m = _finite(row.get("net_capture_5m_bps"), 0.0)
        side = str(row.get("receiver_side") or "").strip().lower()
        if (
            not coin
            or _is_blacklisted_coin(coin, blacklist)
            or settlements < _MIN_SETTLEMENTS
            or oi_usd < _MIN_MICRO_OI_USD
            or net_5m < _MIN_NET_CAPTURE_5M_BPS
            or side not in {"long", "short"}
        ):
            continue
        alpha_bps = min(net_5m * 0.5, _MICRO_MAX_ALPHA_BPS)
        budget = min(per_coin_cap, per_coin_cap * max(0.35, alpha_bps / _MICRO_MAX_ALPHA_BPS))
        out.append(
            _make_intent(
                "liq_funding_alpha", coin, side, alpha_bps, 1.0, budget,
                max(0.25, settlements / 10.0), "settlement_window", 8.0, ts_ms,
            )
        )
    return _scale_intent_group(out, equity_usd * _MICRO_TOTAL_W)


def _extract_cluster_intents(
    liq_snap: Mapping[str, Any],
    *,
    equity_usd: float,
    ts_ms: int,
    blacklist: frozenset[str] = DEFAULT_SHADOW_BLACKLIST,
) -> list[TargetIntent]:
    rows = liq_snap.get("clusters")
    if not isinstance(rows, list):
        return []
    cap = equity_usd * _CLUSTER_TOTAL_W
    out: list[TargetIntent] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        coin = canonicalize_coin(str(row.get("coin") or ""))
        short_liq = max(0.0, _finite(row.get("short_liq_0_2_usd"), 0.0))
        long_liq = max(0.0, _finite(row.get("long_liq_0_2_usd"), 0.0))
        if (
            not coin
            or _is_blacklisted_coin(coin, blacklist)
            or (short_liq < _MIN_CLUSTER_0_2_USD and long_liq < _MIN_CLUSTER_0_2_USD)
        ):
            continue
        if short_liq >= _MIN_CLUSTER_0_2_USD and short_liq >= _MIN_CLUSTER_ASYM * long_liq:
            side, dom_usd, opp_usd = "long", short_liq, long_liq
        elif long_liq >= _MIN_CLUSTER_0_2_USD and long_liq >= _MIN_CLUSTER_ASYM * short_liq:
            side, dom_usd, opp_usd = "short", long_liq, short_liq
        else:
            continue
        asym = dom_usd / max(opp_usd, 100_000.0)
        size_f = min(1.0, dom_usd / 5_000_000.0)
        alpha_bps = min(_CLUSTER_MAX_ALPHA_BPS, 4.0 + 4.0 * size_f + min(asym - 2.0, 4.0))
        out.append(
            _make_intent(
                "liq_funding_alpha", coin, side, alpha_bps, 2.0, min(cap, cap * max(0.40, size_f)),
                max(0.35, 0.4 + 0.1 * min(asym, 6.0)), "batch_hourly", 6.0, ts_ms,
            )
        )
    return _scale_intent_group(out, cap)


def _extract_defi_arb_intents(
    defi_snap: Mapping[str, Any],
    *,
    equity_usd: float,
    ts_ms: int,
    blacklist: frozenset[str] = DEFAULT_SHADOW_BLACKLIST,
) -> list[TargetIntent]:
    per_opp_cap = equity_usd * _DEFI_PER_OPP_W
    out: list[TargetIntent] = []
    for row in defi_snap.get("stable_peg_arb") or []:
        if not isinstance(row, Mapping):
            continue
        slip_5k = _finite(row.get("slippage_5k_bps"), 9999.0)
        net_edge = _finite(row.get("net_peg_arb_bps"), 0.0) - slip_5k
        v_depth = _finite(row.get("virtual_depth_usd"), 0.0)
        if net_edge < _MIN_STABLE_NET_BPS or v_depth < _MIN_STABLE_DEPTH_USD:
            continue
        symbol, side = _parse_stable_symbol_side(row)
        if _is_blacklisted_coin(symbol, blacklist):
            continue
        budget = min(per_opp_cap, max(0.0, v_depth * 0.002))
        if budget > 0.0:
            out.append(
                _make_intent(
                    "hyperevm_defi_arb", symbol, side, min(net_edge, _DEFI_MAX_ALPHA_BPS), 4.0,
                    budget, 0.85, "batch_hourly", max(1.0, slip_5k + 1.0), ts_ms,
                )
            )
    for row in defi_snap.get("lst_depeg_arb") or []:
        if not isinstance(row, Mapping):
            continue
        slip_25k = _finite(row.get("slippage_25k_bps"), 9999.0)
        net_edge = _finite(row.get("nav_discount_bps"), 0.0) - _finite(row.get("pool_fee_bps"), 0.0) - slip_25k
        tvl_usd = _finite(row.get("onchain_tvl_usd"), 0.0)
        symbol = canonicalize_coin(str(row.get("base_symbol") or "KHYPE"))
        if not symbol or _is_blacklisted_coin(symbol, blacklist) or net_edge < _MIN_LST_NET_BPS or tvl_usd < _MIN_LST_TVL_USD:
            continue
        budget = min(per_opp_cap, max(0.0, tvl_usd * 0.02))
        if budget > 0.0:
            out.append(
                _make_intent(
                    "hyperevm_defi_arb", symbol, "long", min(net_edge, _DEFI_MAX_ALPHA_BPS), 4.0,
                    budget, 0.80, "batch_hourly", max(2.0, slip_25k + 1.0), ts_ms,
                )
            )
    return _scale_intent_group(out, equity_usd * _DEFI_TOTAL_W)


DEFAULT_MAX_SNAPSHOT_AGE_MS = 6 * 3_600_000  # 6h (covers 4h cadence + 2h grace)
DEFAULT_MAX_FUTURE_SKEW_MS = 300_000  # 5m clock-skew tolerance


def _snapshot_ts_ms(snap: Mapping[str, Any]) -> int:
    for key in ("observed_at_ms", "generated_at_ms", "ts_ms"):
        val = _int_safe(snap.get(key), 0)
        if val > 0:
            return val
    return 0


def _is_snapshot_fresh(
    snap: Mapping[str, Any] | None,
    *,
    now_ms: int | None,
    max_age_ms: int = DEFAULT_MAX_SNAPSHOT_AGE_MS,
    max_future_skew_ms: int = DEFAULT_MAX_FUTURE_SKEW_MS,
) -> tuple[bool, int]:
    """Validate snapshot timestamp presence and (when ``now_ms`` is given) age/future bounds."""
    if not isinstance(snap, Mapping):
        return False, 0
    snap_ts = _snapshot_ts_ms(snap)
    if snap_ts <= 0:
        return False, 0
    if now_ms is not None and now_ms > 0:
        age_ms = int(now_ms) - snap_ts
        if age_ms < -max(0, int(max_future_skew_ms)):
            return False, snap_ts
        if age_ms > max(0, int(max_age_ms)):
            return False, snap_ts
    return True, snap_ts


def build_stress_alpha_intents_from_snapshots(
    liq_snap: Mapping[str, Any] | None,
    defi_snap: Mapping[str, Any] | None,
    *,
    equity_usd: float = 250_000.0,
    max_total_weight: float = 0.08,
    blacklist: frozenset[str] | set[str] | None = None,
    now_ms: int | None = None,
    max_snapshot_age_ms: int = DEFAULT_MAX_SNAPSHOT_AGE_MS,
    max_future_skew_ms: int = DEFAULT_MAX_FUTURE_SKEW_MS,
) -> StressAlphaIntentBundle:
    """Translate in-memory read-only snapshots into strictly risk-capped stress-alpha intents."""
    eq, total_w = max(0.0, _finite(equity_usd, 0.0)), max(0.0, _finite(max_total_weight, 0.0))
    if eq <= 0.0 or total_w <= 0.0:
        return StressAlphaIntentBundle([], 0, 0, 0.0, 0.0)

    eff_blacklist = (
        frozenset(str(c).strip().upper() for c in blacklist if str(c).strip())
        if blacklist is not None
        else DEFAULT_SHADOW_BLACKLIST
    )
    raw_intents: list[TargetIntent] = []
    liq_ok, liq_ts = _is_snapshot_fresh(
        liq_snap, now_ms=now_ms, max_age_ms=max_snapshot_age_ms, max_future_skew_ms=max_future_skew_ms
    )
    if liq_ok and isinstance(liq_snap, Mapping):
        raw_intents.extend(
            _extract_funding_micro_intents(liq_snap, equity_usd=eq, ts_ms=liq_ts, blacklist=eff_blacklist)
        )
        raw_intents.extend(
            _extract_cluster_intents(liq_snap, equity_usd=eq, ts_ms=liq_ts, blacklist=eff_blacklist)
        )
    defi_ok, defi_ts = _is_snapshot_fresh(
        defi_snap, now_ms=now_ms, max_age_ms=max_snapshot_age_ms, max_future_skew_ms=max_future_skew_ms
    )
    if defi_ok and isinstance(defi_snap, Mapping):
        raw_intents.extend(
            _extract_defi_arb_intents(defi_snap, equity_usd=eq, ts_ms=defi_ts, blacklist=eff_blacklist)
        )

    combined = _scale_intent_group(raw_intents, eq * total_w)
    total_notional = round(sum(abs(i.target_signed_notional_usd) for i in combined), 2)
    weighted_alpha = (
        round(sum(abs(i.target_signed_notional_usd) * abs(i.alpha_bps) for i in combined) / total_notional, 4)
        if total_notional > 0.0
        else 0.0
    )
    return StressAlphaIntentBundle(
        intents=combined,
        liq_funding_count=sum(1 for i in combined if i.strategy_id == "liq_funding_alpha"),
        defi_arb_count=sum(1 for i in combined if i.strategy_id == "hyperevm_defi_arb"),
        total_notional_usd=total_notional,
        expected_weighted_alpha_bps=weighted_alpha,
    )


def _read_snapshot_json(
    data_root: Path,
    subdir: str,
    *,
    now_ms: int | None = None,
    max_age_ms: int = DEFAULT_MAX_SNAPSHOT_AGE_MS,
    max_future_skew_ms: int = DEFAULT_MAX_FUTURE_SKEW_MS,
) -> dict[str, Any] | None:
    for rel in (Path(subdir) / "snapshot.json", Path("paper") / subdir / "snapshot.json"):
        path = data_root / rel
        if not path.is_file():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(raw, dict):
            ok, _ = _is_snapshot_fresh(
                raw, now_ms=now_ms, max_age_ms=max_age_ms, max_future_skew_ms=max_future_skew_ms
            )
            if ok:
                return raw
            return None
    return None


def load_stress_alpha_intents(
    data_root: Path | str,
    *,
    equity_usd: float = 250_000.0,
    max_total_weight: float = 0.08,
    blacklist: frozenset[str] | set[str] | None = None,
    now_ms: int | None = None,
    max_snapshot_age_ms: int = DEFAULT_MAX_SNAPSHOT_AGE_MS,
    max_future_skew_ms: int = DEFAULT_MAX_FUTURE_SKEW_MS,
) -> StressAlphaIntentBundle:
    """Load read-only snapshots under ``data_root`` and emit risk-capped stress-alpha intents."""
    root = Path(data_root)
    return build_stress_alpha_intents_from_snapshots(
        _read_snapshot_json(
            root,
            "hl_liq_funding_alpha",
            now_ms=now_ms,
            max_age_ms=max_snapshot_age_ms,
            max_future_skew_ms=max_future_skew_ms,
        ),
        _read_snapshot_json(
            root,
            "hl_hyperevm_defi",
            now_ms=now_ms,
            max_age_ms=max_snapshot_age_ms,
            max_future_skew_ms=max_future_skew_ms,
        ),
        equity_usd=equity_usd,
        max_total_weight=max_total_weight,
        blacklist=blacklist,
        now_ms=now_ms,
        max_snapshot_age_ms=max_snapshot_age_ms,
        max_future_skew_ms=max_future_skew_ms,
    )
