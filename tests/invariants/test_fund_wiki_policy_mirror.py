"""The Live Desk ``/wiki`` page explains the live fund's policy, so its numbers must be the live ones.

``frontend/src/fundPolicy.json`` mirrors ``config/portfolios/autopilot.yaml``, the rebalance flags in
``config/strategies/autopilot.yaml`` and the guard constants in code. The page kept describing the retired
``fixed_v3`` policy (15% overlay, 0.3% / 0.6% loss budget) after the fund moved to V5 Graduated; this test
fails in the PR that changes the policy until the mirror (and any text it affects) is updated.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from hl_quant import live_stop_watch
from hl_quant.autopilot import reserve_guard
from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.portfolios.allocators import VolTargetSharpePolicy
from hl_quant.autopilot.portfolios.excess import MAX_DRAWDOWN_PCT, MIN_DAYS
from hl_quant.autopilot.portfolios.spec import primary_policy
from hl_quant.autopilot.risk_budget import MAX_ACTIVE_SLEEVE_WEIGHT, RISK_ON
from hl_quant.hl_circuit_breaker import CircuitBreakerConfig

ROOT = Path(__file__).resolve().parents[2]
MIRROR = ROOT / "frontend" / "src" / "fundPolicy.json"


def _live_policy() -> dict[str, Any]:
    policy = primary_policy(ROOT / "config")
    # The page describes this allocator in words; another type needs new texts, not only new numbers.
    assert type(policy) is VolTargetSharpePolicy
    doc = yaml.safe_load((ROOT / "config" / "strategies" / "autopilot.yaml").read_text(encoding="utf-8"))
    pool = doc["promoted_alpha_pool_graduation"]

    def flag(name: str) -> float:
        return float(doc["value_flags"][name]["default"])

    cfg = policy.configure(
        AutopilotConfig(
            rebalance_deadband_pct=flag("rebalance-deadband-pct"),
            rebalance_l1_deadband_pct=flag("rebalance-l1-deadband-pct"),
            min_rebalance_interval_hours=flag("min-rebalance-interval-hours"),
            max_rebalance_step_weight=flag("max-rebalance-step-weight"),
        )
    )
    breaker = CircuitBreakerConfig()
    allowed = set(policy.selection.allowed or ())
    return {
        "policy_id": policy.name,
        "policy_label": "V5 Graduated",
        "yield_stack_weight": dict(policy.core)["hyperevm_yield_stack"],
        "reserve_floor": policy.reserve_floor,
        "active_budget": policy.active_budget,
        "max_sleeve_weight": policy.max_sleeve_weight,
        "target_ann_vol_pct": policy.target_ann_vol_pct,
        "min_history_days": policy.min_history_days,
        "lookback_days": policy.lookback_days,
        "prior_weights": dict(policy.prior_weights),
        "risk_on_sleeves": sorted(allowed & set(RISK_ON)),
        "limits": {
            key: getattr(policy, key)
            for key in (
                "xs_cap",
                "coin_cap",
                "net_delta_cap",
                "freeze_loss",
                "defensive_loss",
                "defensive_drawdown",
                "portable_alpha_overlay_cap",
            )
        },
        "max_active_sleeve_ceiling": MAX_ACTIVE_SLEEVE_WEIGHT,
        "sleeve_dd_warn_pct": cfg.sleeve_dd_warn_pct,
        "sleeve_dd_stop_pct": cfg.sleeve_dd_stop_pct,
        "rebalance": {
            "deadband_pct": cfg.rebalance_deadband_pct,
            "l1_deadband_pct": cfg.rebalance_l1_deadband_pct,
            "min_interval_hours": cfg.min_rebalance_interval_hours,
            "max_step_weight": cfg.max_rebalance_step_weight,
            "max_payback_days": cfg.max_rebalance_payback_days,
        },
        "pool": {
            "sandbox_cap": pool["sandbox_weight_cap"],
            "sandbox_min_days": pool["sandbox_min_hours"] / 24,
            "core_cap": pool["core_weight_cap"],
            "core_min_days": pool["core_min_hours"] / 24,
        },
        "guards": {
            "peg_limit_bps": reserve_guard.PEG_LIMIT_BPS,
            "peg_ttl_minutes": reserve_guard.PEG_TTL_MS / 60_000,
            "protocol_ttl_hours": reserve_guard.SNAPSHOT_TTL_MS / 3_600_000,
            "stop_poll_seconds": live_stop_watch.POLL_SECONDS,
            "stop_cooldown_minutes": live_stop_watch.TRIGGER_COOLDOWN_MS / 60_000,
            "breaker_cooldown_minutes": breaker.degraded_cooldown_minutes,
            "breaker_oracle_dev_pct": breaker.max_mark_oracle_dev_pct,
        },
        "promotion": {"min_days": MIN_DAYS, "max_drawdown_pct": MAX_DRAWDOWN_PCT},
    }


def test_wiki_policy_mirror_matches_the_live_policy() -> None:
    mirror = json.loads(MIRROR.read_text(encoding="utf-8"))
    assert mirror == _live_policy(), (
        "frontend/src/fundPolicy.json no longer matches the live fund policy; update it together with the "
        "/wiki texts in frontend/src/fundGuideData.ts"
    )


def test_wiki_label_names_the_live_portfolio() -> None:
    doc = yaml.safe_load((ROOT / "config" / "portfolios" / "autopilot.yaml").read_text(encoding="utf-8"))
    label = json.loads(MIRROR.read_text(encoding="utf-8"))["policy_label"]
    assert doc["name"].endswith(label), f"/wiki calls the policy {label!r}, the config names it {doc['name']!r}"
