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
from hl_quant.portfolio import issuer_peg

ROOT = Path(__file__).resolve().parents[2]
MIRROR = ROOT / "frontend" / "src" / "fundPolicy.json"
WIKI_PAGE = ROOT / "docs" / "wiki" / "Autopilot-Payback-and-Q4-2026-Quant-Upgrades.md"
TABLE_START, TABLE_END = "<!-- fund-policy:start -->\n", "<!-- fund-policy:end -->"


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
        "evidence_full_t": policy.evidence_full_t,
        "prior_weights": dict(policy.prior_weights),
        "risk_on_sleeves": sorted(allowed & set(RISK_ON)),
        "limits": {
            key: getattr(policy, key)
            for key in (
                "xs_cap",
                "coin_cap",
                "coin_risk_cap",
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
            "issuer_reading_minutes": issuer_peg.SAMPLE_INTERVAL_MS / 60_000,
            "issuer_no_buy_below": issuer_peg.NO_BUY_BELOW,
            "issuer_stop_below": issuer_peg.STOP_BELOW,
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


def _pct(fraction: float) -> str:
    return f"{fraction * 100:g}%"


def _policy_table(p: dict[str, Any]) -> str:
    """The policy table of the Autopilot wiki page, built from the mirror."""
    lim, reb, pool = p["limits"], p["rebalance"], p["pool"]
    overlay = lim["portable_alpha_overlay_cap"]
    rows = [
        ("Аллокатор", f"`{p['policy_id']}`, цель по волатильности {p['target_ann_vol_pct']:g}% годовых"),
        ("Ядро Yield Stack", _pct(p["yield_stack_weight"])),
        ("Активные стратегии", f"до {_pct(p['active_budget'])}, каждая до {_pct(p['max_sleeve_weight'])}"),
        ("Полный вес стратегии", f"при t-статистике {p['evidence_full_t']:g} над Tier-0, ниже — пропорционально"),
        ("Резерв Tier-0", f"не меньше {_pct(p['reserve_floor'])}"),
        ("Portable Alpha overlay", f"до {_pct(overlay)}" if overlay else "выключен"),
        ("Пул альф: тень → Sandbox → Core", f"0% → до {_pct(pool['sandbox_cap'])} → до {_pct(pool['core_cap'])}"),
        ("Все XS-корзины и пул альф", f"не больше {_pct(lim['xs_cap'])}"),
        ("Одна монета / нетто-дельта", f"{_pct(lim['coin_cap'])} / {_pct(lim['net_delta_cap'])}"),
        ("Одна монета: вес × дневная волатильность", f"не больше {_pct(lim['coin_risk_cap'])}"),
        ("Убыток за день: freeze / defensive", f"{_pct(lim['freeze_loss'])} / {_pct(lim['defensive_loss'])}"),
        ("Просадка от пика: defensive", _pct(lim["defensive_drawdown"])),
        ("Просадка стратегии: вес ×½ / 0", f"{p['sleeve_dd_warn_pct']:g}% / {p['sleeve_dd_stop_pct']:g}%"),
        ("Коридор: одна стратегия / сумма", f"{reb['deadband_pct']:g}% / {reb['l1_deadband_pct']:g}%"),
        ("Пауза / шаг ребаланса", f"{reb['min_interval_hours']:g} ч / {_pct(reb['max_step_weight'])}"),
        ("Окупаемость комиссий", f"не дольше {reb['max_payback_days']:g} дней"),
    ]
    return "| Правило | Значение |\n|---|---|\n" + "".join(f"| {name} | {value} |\n" for name, value in rows)


def test_autopilot_wiki_page_quotes_the_live_policy() -> None:
    page = WIKI_PAGE.read_text(encoding="utf-8")
    expected = _policy_table(json.loads(MIRROR.read_text(encoding="utf-8")))
    actual = page.split(TABLE_START, 1)[1].split(TABLE_END, 1)[0]
    assert actual == expected, f"replace the policy table in {WIKI_PAGE.name} with:\n{expected}"
