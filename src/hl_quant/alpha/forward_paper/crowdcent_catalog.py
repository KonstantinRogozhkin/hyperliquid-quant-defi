"""Loader for the 2 isolated 0%-capital CrowdCent forward-paper tracks (``crowdcent_v1``)."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

from hl_quant.alpha.forward_paper.goal100_catalog import Goal100Spec

CROWDCENT_FP_SPECS_PATH = Path(__file__).with_name("crowdcent_specs.json")
CROWDCENT_FP_GROUP = "crowdcent_v1"
CROWDCENT_FEED_DIR_NAME = "hl_crowdcent"


@lru_cache(maxsize=1)
def load_crowdcent_fp_catalog() -> tuple[Goal100Spec, ...]:
    """Load the CrowdCent v1 forward-paper specs from JSON."""
    raw = json.loads(CROWDCENT_FP_SPECS_PATH.read_text(encoding="utf-8"))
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
                rebalance_hours=int(item.get("rebalance_hours", 240)),
                target_cycles=int(item.get("target_cycles", 6)),
                research_sharpe=float(item.get("research_sharpe", 0.0)),
                research_apr_pct=float(item.get("research_apr_pct", 0.0)),
                research_max_dd_pct=float(item.get("research_max_dd_pct", 0.0)),
                taker_fee_bps=float(item.get("taker_fee_bps", 5.0)),
                maker_fee_bps=float(item.get("maker_fee_bps", 1.5)),
                initial_capital_usd=float(item.get("initial_capital_usd", 25_000.0)),
                kernel=str(item["kernel"]),
                params=dict(item.get("params") or {}),
                group=CROWDCENT_FP_GROUP,
                signal_version=int(item.get("signal_version", 1)),
            )
        )
    return tuple(specs)
