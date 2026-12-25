"""What the on-chain scan (H6) tells the global circuit breaker: a market stress, a dead scan or nothing."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.common.num import as_float
from hl_quant.execution.breaker_freshness import H6_FEED_STALE, h6_feed_gap

if TYPE_CHECKING:
    from hl_quant.hl_circuit_breaker import CircuitBreakerConfig


def h6_reason(snapshot_path: Path, cfg: CircuitBreakerConfig, now_ms: int) -> dict[str, str] | None:
    """The breaker reason of the H6 snapshot: a gap in a systemic coin, or in several smaller ones at once."""
    if not snapshot_path.is_file():
        return None  # the scan has never run here; an old or broken file is a scan that stopped
    oc: Any = read_json_safe(snapshot_path)
    feed_gap = h6_feed_gap(oc, now_ms)
    if feed_gap:
        return {"source": "onchain_events", "code": H6_FEED_STALE, "detail": feed_gap}
    h6_events = oc.get("h6_events")
    systemic_set = {c.upper() for c in cfg.h6_systemic_coins}
    systemic_hits: list[dict[str, Any]] = []
    all_critical_hits: list[dict[str, Any]] = []
    for ev in h6_events if isinstance(h6_events, list) else []:
        if not isinstance(ev, dict):
            continue
        st_type = str(ev.get("stress_type") or "").upper()
        if bool(ev.get("alert")) and st_type in ("CRASH_BOOK_STRESS", "ORACLE_DECOUPLING"):
            all_critical_hits.append(ev)
            coin_u = str(ev.get("coin") or "").upper()
            if coin_u in systemic_set or as_float(ev.get("day_vol_usd")) >= cfg.h6_systemic_min_day_vol_usd:
                systemic_hits.append(ev)
    contagion = all_critical_hits if len(all_critical_hits) >= cfg.h6_min_alt_alerts_for_contagion else []
    trigger_hits = systemic_hits or contagion
    if trigger_hits:
        stress_type = str(trigger_hits[0].get("stress_type") or "").upper()
        hit_coins = [str(ev.get("coin") or "").upper() for ev in trigger_hits if ev.get("coin")]
        coins = f"coins={','.join(hit_coins[:4])} " if hit_coins else ""
        return {"source": "onchain_events", "code": "h6_critical_stress", "detail": f"{coins}stress_type={stress_type}"}
    h6 = dict_or_empty(oc.get("h6_regime") or oc.get("funding_regime"))
    regime = str(h6.get("regime") or oc.get("h6_stress_regime") or "").upper()
    if regime in ("CRITICAL", "EXTREME_STRESS", "HALT"):
        return {"source": "onchain_events", "code": "h6_critical_stress", "detail": f"regime={regime}"}
    return None
