"""Unified MM universe reconciliation across calibration, 60s markout toxicity, and InstrumentRegistry.

Pure domain module (zero network, SQLite, or outer-layer imports) returning one canonical,
non-toxic MM coin list shared by ``hl_mm_avellaneda_stoikov`` and ``LowLatencyExecutionRunner``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hl_quant.domain.instruments import (
    InstrumentRegistry,
    canonicalize_coin,
    is_hip3_growth_market,
)

if TYPE_CHECKING:
    from hl_quant.alpha.mm.toxicity import ToxicCoinEvictionConfig

DEFAULT_LIQUID_HIP3_GROWTH_FALLBACKS: tuple[str, ...] = (
    "xyz:NVDA",
    "xyz:TSLA",
    "xyz:SP500",
    "xyz:XYZ100",
    "xyz:SILVER",
    "xyz:CL",
    "xyz:PLTR",
)

__all__ = [
    "DEFAULT_LIQUID_HIP3_GROWTH_FALLBACKS",
    "UnifiedMMUniverseResult",
    "resolve_unified_mm_universe",
]


def _liquid_fallback_env_enabled() -> bool:
    return str(os.environ.get("HL_MM_LIQUID_FALLBACK_ENABLED", "")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


@dataclass(frozen=True, slots=True)
class UnifiedMMUniverseResult:
    """Reconciled, non-toxic MM universe decision."""

    selected_coins: list[str]
    evicted_toxic_coins: dict[str, str]
    source_calibration_coins: list[str]
    registry_filtered_out: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_coins": list(self.selected_coins),
            "evicted_toxic_coins": dict(self.evicted_toxic_coins),
            "source_calibration_coins": list(self.source_calibration_coins),
            "registry_filtered_out": list(self.registry_filtered_out),
        }


def _safe_read_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except Exception:
        return {}


def _safe_float(val: object, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _safe_int(val: object, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return int(x) if math.isfinite(x) else default


def _load_ranked_calibration_coins(cal_doc: Mapping[str, Any]) -> list[str]:
    from hl_quant.alpha.mm.toxicity import is_calibration_entry_healthy

    ranked: list[tuple[float, float, str]] = []
    for raw_coin, meta in cal_doc.items():
        if not isinstance(meta, Mapping):
            continue
        if not is_calibration_entry_healthy(meta):
            continue
        coin = str(raw_coin or "").strip()
        if not coin:
            continue
        r2 = _safe_float(meta.get("r2_fit"), 0.0)
        min_sp = _safe_float(meta.get("implied_min_half_spread_bps"), 0.0)
        ranked.append((-r2, min_sp, coin))
    ranked.sort()
    return [coin for _, _, coin in ranked]


def _is_registry_allowed(coin: str, registry: InstrumentRegistry | None) -> bool:
    if registry is None:
        return True
    canon = canonicalize_coin(coin)
    if not canon:
        return False
    policy = getattr(registry, "_default_policy", None)
    if policy is not None and policy.blacklist:
        bl = {canonicalize_coin(b).upper() for b in policy.blacklist} | {
            str(b).strip().upper() for b in policy.blacklist
        }
        base = canon.split(":", 1)[-1].upper() if ":" in canon else canon.upper()
        if canon.upper() in bl or base in bl:
            return False

    spec = registry.get(canon)
    if spec is not None:
        if spec.is_delisted or not spec.is_eligible:
            return False
        if spec.oi_usd > 0.0 or spec.day_vol_usd > 0.0 or spec.impact_spread_bps is not None:
            ok, _ = registry.evaluate_eligibility(canon)
            if not ok:
                return False
        elif policy is not None:
            is_hip3 = spec.dex is not None
            if is_hip3 and not policy.allow_hip3:
                return False
            if is_hip3 and policy.hip3_growth_only and not spec.growth_mode:
                return False
        return True

    if policy is not None:
        is_hip3 = ":" in canon
        if is_hip3 and not policy.allow_hip3:
            return False
        if is_hip3 and policy.hip3_growth_only and not is_hip3_growth_market(canon):
            return False
    return True


def resolve_unified_mm_universe(
    data_root: Path,
    registry: InstrumentRegistry | None = None,
    *,
    fallback_coins: Sequence[str] = (),
    eviction_config: ToxicCoinEvictionConfig | None = None,
    max_coins: int = 6,
    min_active_coins: int = 2,
    liquid_fallback_coins: Sequence[str] = DEFAULT_LIQUID_HIP3_GROWTH_FALLBACKS,
    supplement_liquid_fallbacks: bool | None = None,
) -> UnifiedMMUniverseResult:
    """Reconcile calibration, rolling 60s markout toxicity, and InstrumentRegistry into one MM universe."""
    from hl_quant.alpha.mm.toxicity import evaluate_toxic_coin_eviction

    root = Path(data_root)
    cal_doc = _safe_read_json_dict(root / "hl_mm_calibration" / "calibration.json")
    source_calibration_coins = _load_ranked_calibration_coins(cal_doc)

    summary_doc = _safe_read_json_dict(root / "hl_mm_paper_queue" / "summary.json")
    if not summary_doc:
        summary_doc = _safe_read_json_dict(root / "hl_mm_testnet" / "summary.json")

    raw_summaries = summary_doc.get("summaries")
    summaries: Mapping[str, Any] = raw_summaries if isinstance(raw_summaries, Mapping) else {}

    evicted_toxic_coins: dict[str, str] = {}
    evicted_canon_keys: set[str] = set()
    summary_healthy_coins: list[str] = []

    for raw_coin, row in summaries.items():
        if not isinstance(row, Mapping):
            continue
        coin_name = str(row.get("coin") or raw_coin or "").strip()
        if not coin_name:
            continue
        mk60_raw = row.get("vw_markout_60s_bps")
        if mk60_raw is None:
            mk60_raw = row.get("realized_vw_markout_60s_bps")
        mk60 = _safe_float(mk60_raw, 0.0)
        mk1 = _safe_float(row.get("vw_markout_1s_bps"), 0.0)
        fills_raw = row.get("fills_count") if row.get("fills_count") is not None else row.get("fills")
        adv_raw = (
            row.get("adverse_fills_count")
            if row.get("adverse_fills_count") is not None
            else row.get("adverse_fills")
        )
        decision = evaluate_toxic_coin_eviction(
            coin_name,
            vw_markout_60s_bps=mk60,
            vw_markout_1s_bps=mk1,
            fills=_safe_int(fills_raw, 0),
            adverse_fills=_safe_int(adv_raw, 0),
            config=eviction_config,
        )
        if decision.evicted:
            evicted_toxic_coins[coin_name] = decision.reason
            evicted_canon_keys.add(canonicalize_coin(coin_name).upper())
        else:
            halt_reason = str(row.get("halt_reason") or "").strip()
            if halt_reason != "dropped_from_universe_unwind":
                summary_healthy_coins.append(coin_name)

    for raw_coin, meta in cal_doc.items():
        if not isinstance(meta, Mapping) or meta.get("toxic_at_calibration") is not True:
            continue
        coin_name = str(meta.get("coin") or raw_coin or "").strip()
        if not coin_name:
            continue
        key = canonicalize_coin(coin_name).upper()
        if not key or key in evicted_canon_keys:
            continue
        rej = str(meta.get("calibration_reject_reason") or "toxic_at_calibration").strip()
        evicted_toxic_coins[coin_name] = (
            rej if rej.startswith("toxic_at_calibration:") else f"toxic_at_calibration:{rej}"
        )
        evicted_canon_keys.add(key)

    raw_active = summary_doc.get("active_universe")
    active_coins: list[str] = (
        [str(c).strip() for c in raw_active if str(c or "").strip()]
        if isinstance(raw_active, list)
        else []
    )

    candidates: list[str] = []
    seen_canon: set[str] = set()
    for group in (source_calibration_coins, active_coins, summary_healthy_coins, fallback_coins):
        for raw_c in group:
            c = str(raw_c or "").strip()
            if not c:
                continue
            key = canonicalize_coin(c).upper()
            if not key or key in seen_canon:
                continue
            seen_canon.add(key)
            candidates.append(c)

    selected_coins: list[str] = []
    selected_canon: set[str] = set()
    registry_filtered_out: list[str] = []
    filtered_canon: set[str] = set()
    cap = max(0, int(max_coins))

    for coin in candidates:
        key = canonicalize_coin(coin).upper()
        if key in evicted_canon_keys:
            continue
        if not _is_registry_allowed(coin, registry):
            if key not in filtered_canon:
                filtered_canon.add(key)
                registry_filtered_out.append(coin)
            continue
        if cap == 0 or len(selected_coins) < cap:
            if cap > 0:
                selected_coins.append(coin)
                selected_canon.add(key)

    eff_supplement = (
        bool(supplement_liquid_fallbacks)
        if supplement_liquid_fallbacks is not None
        else _liquid_fallback_env_enabled()
    )
    target_min = min(max(0, int(min_active_coins)), cap) if cap > 0 else 0
    if eff_supplement and target_min > 0 and len(selected_coins) < target_min:
        for raw_fb in liquid_fallback_coins:
            fb_coin = str(raw_fb or "").strip()
            if not fb_coin:
                continue
            key = canonicalize_coin(fb_coin).upper()
            if not key or key in selected_canon or key in evicted_canon_keys:
                continue
            if not _is_registry_allowed(fb_coin, registry):
                if key not in filtered_canon:
                    filtered_canon.add(key)
                    registry_filtered_out.append(fb_coin)
                continue
            selected_coins.append(fb_coin)
            selected_canon.add(key)
            if len(selected_coins) >= target_min:
                break

    return UnifiedMMUniverseResult(
        selected_coins=selected_coins,
        evicted_toxic_coins=evicted_toxic_coins,
        source_calibration_coins=source_calibration_coins,
        registry_filtered_out=registry_filtered_out,
    )
