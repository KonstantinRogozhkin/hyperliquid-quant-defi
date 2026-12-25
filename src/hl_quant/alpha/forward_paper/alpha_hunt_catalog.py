"""Loader for the 4 pure-NumPy/Pandas Multi-Class Alpha Hunt forward-paper strategies (0% capital)."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

from hl_quant.alpha.forward_paper.goal100_catalog import Goal100Spec

ALPHA_HUNT_SPECS_PATH = Path(__file__).with_name("alpha_hunt_specs.json")
ALPHA_HUNT_GROUP = "alpha_hunt_v1"


@lru_cache(maxsize=1)
def load_alpha_hunt_catalog() -> tuple[dict[str, tuple[str, ...]], tuple[Goal100Spec, ...]]:
    """Load reusable universes and the 4 Alpha Hunt v1 forward-paper specs from JSON."""
    raw = json.loads(ALPHA_HUNT_SPECS_PATH.read_text(encoding="utf-8"))
    universes: dict[str, tuple[str, ...]] = {
        str(k): tuple(str(sym) for sym in v)
        for k, v in (raw.get("universes") or {}).items()
        if isinstance(v, list)
    }
    specs: list[Goal100Spec] = []
    for item in raw.get("strategies") or []:
        specs.append(
            Goal100Spec(
                candidate_id=str(item["candidate_id"]),
                rank=int(item["rank"]),
                tier=str(item["tier"]),
                division=str(item["division"]),
                pipeline_route=str(item["pipeline_route"]),
                target_phase=str(item["target_phase"]),
                family=str(item["family"]),
                label_en=str(item["label_en"]),
                label_ru=str(item["label_ru"]),
                venues=tuple(str(v) for v in (item.get("venues") or ())),
                rebalance_hours=int(item.get("rebalance_hours", 48)),
                target_cycles=int(item.get("target_cycles", 15)),
                research_sharpe=float(item.get("research_sharpe", 0.0)),
                research_apr_pct=float(item.get("research_apr_pct", 0.0)),
                research_max_dd_pct=float(item.get("research_max_dd_pct", 0.0)),
                taker_fee_bps=float(item.get("taker_fee_bps", 5.0)),
                maker_fee_bps=float(item.get("maker_fee_bps", 1.5)),
                initial_capital_usd=float(item.get("initial_capital_usd", 25_000.0)),
                kernel=str(item["kernel"]),
                params=dict(item.get("params") or {}),
                group=ALPHA_HUNT_GROUP,
                signal_version=int(item.get("signal_version", 1)),
            )
        )
    return universes, tuple(specs)


def alpha_hunt_required_yf_tickers() -> tuple[str, ...]:
    """Return Yahoo Finance tickers required by Alpha Hunt overlays (Cboe SKEW tail-risk feed)."""
    return ("^SKEW",)
