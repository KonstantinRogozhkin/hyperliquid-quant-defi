"""Multi-portfolio fund: portfolio configs, allocator plug-ins, the portfolio runner and the comparison page."""

from __future__ import annotations

from dataclasses import fields, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.risk_budget import DAY_MS, NEUTRAL, RESERVE, FixedTargetPolicy
from hl_quant.autopilot.tick import run_autopilot_tick
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.autopilot.portfolios import load_portfolio_specs, run_portfolio_ticks
from hl_quant.autopilot.portfolios.allocators import (
    EvidencePortfolioPolicy,
    SleeveSelection,
    StatisticalPolicy,
    track_stats,
)
from hl_quant.autopilot.portfolios.funding_study import FUNDING_ARMS, V5_ARMS, V5_DEC30_ARMS, public_study
from hl_quant.autopilot.portfolios.spec import PortfolioConfigError, parse_portfolio, primary_policy
from hl_quant.autopilot.portfolios.summary import fund_portfolios_summary
from hl_quant.metrics import render_prometheus_metrics
from hl_quant.hl_portfolio_compare import build_portfolio_compare_payload
from tests.live_fund import dec30_policy, live_fund_config

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config"
T0 = 20500 * DAY_MS + 3_600_000
MARKET = {
    "closes": {"BTC": [100.0 + i for i in range(75)], "ETH": [50.0 - i / 10 for i in range(75)]},
    "mids": {"BTC": 175.0, "ETH": 42.0},
    "funding": {"BTC": 10.0, "ETH": -5.0},
}
V1_SLEEVES = [
    "cex_dex_paper",
    "micro_alpha_paper",
    "xs_funding_shock_paper",
    "xs_funding_vr_paper",
    "xs_clv_pressure_paper",
]


def _sleeve(daily: list[float]) -> dict:
    """A live sleeve whose ticks are exactly one day apart."""
    return {"active": True, "full_returns": list(daily), "full_returns_dt_hours": [24.0] * len(daily)}


def _doc(**overrides) -> dict:
    doc = {
        "id": "test_pf",
        "name": "Test",
        "allocator": {"type": "max_sharpe", "params": {"core": {"hyperevm_yield_stack": 0.4}, "active_budget": 0.4}},
        "selection": {"allowed": ["cex_dex_paper"]},
    }
    doc.update(overrides)
    return doc


# --- configs -------------------------------------------------------------------------------------


def test_repo_portfolios_load_with_the_live_fund_as_primary() -> None:
    specs = {s.id: s for s in load_portfolio_specs(REPO_CONFIG)}
    assert set(specs) >= {"autopilot", "evidence", "max_sharpe", "risk_parity"}
    primary = specs["autopilot"]
    # The live fund's file is its policy: graduation-gated Vol-Target Sharpe (v5_live_graduated).
    assert primary.is_primary and primary.policy == primary_policy(REPO_CONFIG)
    assert primary.allocator == "vol_target_sharpe" and primary.policy.name == "v5_live_graduated"
    assert primary.state_dir(Path("/d")) == Path("/d/hl_autopilot")
    assert isinstance(specs["evidence"].policy, EvidencePortfolioPolicy)
    assert isinstance(specs["max_sharpe"].policy, StatisticalPolicy) and specs["max_sharpe"].allocator == "max_sharpe"
    assert specs["max_sharpe"].state_dir(Path("/d")) == Path("/d/hl_portfolios/max_sharpe")
    assert not specs["risk_parity"].enabled
    # astra_v3_tilt is a 1-to-1 virtual challenger matching every limit of frozen V3 control (lab_v3_control).
    astra = specs["astra_v3_tilt"]
    v3_base = specs["lab_v3_control"].policy
    assert v3_base is not None
    assert astra.enabled and not astra.is_primary and astra.cohort is None
    assert astra.allocator == "ai_decision"
    from dataclasses import fields as dc_fields
    from hl_quant.autopilot.portfolios.allocators import AiDecisionPolicy
    from hl_quant.autopilot.risk_budget import PaperRiskPolicy

    assert isinstance(astra.policy, AiDecisionPolicy)
    assert astra.policy.model_id == "gpt:gpt-6.3-astra@xhigh"
    assert astra.policy.bounded_tilt_max == pytest.approx(0.10)
    assert primary.policy is not None
    for f in dc_fields(PaperRiskPolicy):
        assert getattr(astra.policy, f.name) == getattr(v3_base, f.name), f.name
    # The V5 challengers keep the limits the live fund had before it measured its XS books by coin (Dec 22).
    v5_base = specs["v5_study_control"].policy
    assert v5_base is not None
    lab_v5 = specs["lab_v5_dvol_vrp"]
    assert lab_v5.enabled and not lab_v5.is_primary and lab_v5.policy is not None
    for f in dc_fields(PaperRiskPolicy):
        assert getattr(lab_v5.policy, f.name) == getattr(v5_base, f.name), f.name
    for spec in specs.values():
        if spec.id in V5_DEC30_ARMS:
            assert spec.policy is not None
            for f in dc_fields(PaperRiskPolicy):
                expected = 0.10 if (spec.id, f.name) == ("v5_dec30_xs10", "xs_cap") else getattr(primary.policy, f.name)
                assert getattr(spec.policy, f.name) == expected, (spec.id, f.name)
            continue
        if spec.id in V5_ARMS:
            assert spec.enabled and not spec.is_primary and spec.policy is not None
            for f in dc_fields(PaperRiskPolicy):
                expected = 0.18 if (spec.id, f.name) == ("v5_study_half_xs", "xs_cap") else getattr(v5_base, f.name)
                assert getattr(spec.policy, f.name) == expected, (spec.id, f.name)
            continue
        if spec.id in FUNDING_ARMS:
            assert spec.enabled and not spec.is_primary and spec.cohort is None and spec.capital_usd == 250_000
            assert isinstance(spec.policy, FixedTargetPolicy)
            for f in dc_fields(PaperRiskPolicy):
                assert getattr(spec.policy, f.name) == getattr(v3_base, f.name)
            continue
        if spec.id in {"lab_v3_control", "lab_v3_half_overlay", "lab_v3_funding_vr"}:
            assert spec.enabled and not spec.is_primary and isinstance(spec.policy, FixedTargetPolicy)
            for f in dc_fields(PaperRiskPolicy):
                expected = getattr(v3_base, f.name)
                if spec.id == "lab_v3_half_overlay" and f.name == "portable_alpha_overlay_cap":
                    expected /= 2
                assert getattr(spec.policy, f.name) == expected, f.name
            v3_ctrl = specs["lab_v3_control"].policy
            assert isinstance(v3_ctrl, FixedTargetPolicy)
            targets = v3_ctrl.target_map()
            if spec.id == "lab_v3_funding_vr":
                targets.update(promoted_alpha_pool_paper=0.30, xs_funding_vr_paper=0.025, tier0_lending_reserve=0.075)
            assert spec.policy.target_map() == targets
            continue
        if spec.id == "lab_live_evidence":
            for f in dc_fields(PaperRiskPolicy):
                assert getattr(spec.policy, f.name) == getattr(primary.policy, f.name), f.name
            continue
        if spec.cohort is not None or spec.is_primary or spec.id in {"astra_v3_tilt", "v4_ortho_2x", "v5_target_30", "lab_v5_dvol_vrp", "lab_v5_cboe_skew", "lab_v5_finzdata_macro"}:
            continue  # forward-trial arms, live V5 primary, and V3/V4/V5 challengers keep their own configured limits
        # Virtual benchmark portfolios of the market-neutral fund keep profile N's limits.
        assert spec.policy is not None
        assert spec.policy.net_delta_cap == NEUTRAL.net_delta_cap
        assert spec.policy.cta_cap == NEUTRAL.cta_cap
        assert spec.policy.coin_cap == NEUTRAL.coin_cap
    # The new portfolios hold the same sleeves as V1, and no Crisis-CTA.
    for pid in ("evidence", "max_sharpe"):
        policy = specs[pid].policy
        assert isinstance(policy, (EvidencePortfolioPolicy, StatisticalPolicy))
        assert sorted(policy.selection.allowed) == sorted(V1_SLEEVES)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"allocator": {"type": "magic"}}, "allocator.type"),
        ({"selection": {"allowed": ["no_such_sleeve"]}}, "unknown sleeves"),
        ({"limits": {"leverage": 3}}, "unknown limits"),
        ({"id": "autopilot"}, "primary"),
        ({"runner": "primary"}, "primary"),
        ({"id": "Bad Id"}, "id must match"),
        (
            {
                "allocator": {
                    "type": "max_sharpe",
                    "params": {"core": {"hyperevm_yield_stack": 0.8}, "active_budget": 0.4},
                }
            },
            "exceed",
        ),
        (
            {"allocator": {"type": "fixed", "targets": {"cex_dex_paper": 0.7, "micro_alpha_paper": 0.5}}},
            "more than 100%",
        ),
        ({"allocator": {"type": "evidence", "params": {"warp": 1}}}, "unknown evidence params"),
        ({"capital_usd": -5}, "positive"),
    ],
)
def test_invalid_portfolio_files_are_rejected(override: dict, message: str) -> None:
    with pytest.raises(PortfolioConfigError, match=message):
        parse_portfolio(_doc(**override), "test.yaml")


def test_limits_override_the_named_risk_profile_and_fixed_targets_build_a_fixed_policy() -> None:
    spec = parse_portfolio(
        _doc(
            risk_profile="neutral",
            limits={"net_delta_cap": 0.01},
            allocator={"type": "fixed", "targets": {"cex_dex_paper": 0.2, "hyperevm_yield_stack": 0.5}},
            selection=None,
        ),
        "t.yaml",
    )
    assert isinstance(spec.policy, FixedTargetPolicy)
    assert spec.policy.net_delta_cap == 0.01 and spec.policy.xs_cap == NEUTRAL.xs_cap
    assert spec.policy.target_map() == {"cex_dex_paper": 0.2, "hyperevm_yield_stack": 0.5}


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    folder = tmp_path / "portfolios"
    folder.mkdir()
    for name in ("a.yaml", "b.yaml"):
        (folder / name).write_text(yaml.safe_dump(_doc()), encoding="utf-8")
    with pytest.raises(PortfolioConfigError, match="duplicate"):
        load_portfolio_specs(tmp_path)


# --- allocators ----------------------------------------------------------------------------------


def _base() -> dict[str, float]:
    return {"hyperevm_yield_stack": 0.3, RESERVE: 0.2, "crisis_cta": 0.05, **{k: 0.09 for k in V1_SLEEVES}}


def test_max_sharpe_prefers_the_better_sleeve_drops_losers_and_respects_budget() -> None:
    rng = np.random.default_rng(1)
    good = list(0.0006 + 0.0002 * rng.standard_normal(40))
    meh = list(0.0003 + 0.0008 * rng.standard_normal(40))
    bad = list(-0.0005 + 0.0003 * rng.standard_normal(40))
    sleeves = {
        "cex_dex_paper": _sleeve(good),
        "micro_alpha_paper": _sleeve(meh),
        "xs_funding_shock_paper": _sleeve(bad),
        "xs_funding_vr_paper": _sleeve(good[:3]),  # too young: incubates
        "xs_clv_pressure_paper": {"active": False},
    }
    policy = StatisticalPolicy(
        method="max_sharpe",
        selection=SleeveSelection(allowed=tuple(V1_SLEEVES)),
        core=(("hyperevm_yield_stack", 0.45),),
        active_budget=0.40,
        max_sleeve_weight=0.20,
        incubation_weight=0.01,
    )
    weights, record = policy.allocate(sleeves, _base(), tier0_apr_pct=4.0, min_tier0_weight=0.10)
    assert weights["hyperevm_yield_stack"] == pytest.approx(0.45)
    assert weights["crisis_cta"] == 0.0  # not allowed
    assert weights["xs_funding_shock_paper"] == 0.0  # negative excess over Tier-0
    assert weights["xs_funding_vr_paper"] == pytest.approx(0.01)
    assert weights["cex_dex_paper"] == pytest.approx(0.20)  # capped
    assert 0.0 < weights["micro_alpha_paper"] <= 0.20
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights[RESERVE] >= 0.10
    assert record["dropped_by_selection"] == {"xs_clv_pressure_paper": "inactive"}
    assert record["incubating"] == ["xs_funding_vr_paper"]


def test_risk_parity_weights_are_inverse_volatility() -> None:
    rng = np.random.default_rng(2)
    calm = list(0.0002 + 0.0005 * rng.standard_normal(30))
    wild = list(0.0002 + 0.0020 * rng.standard_normal(30))
    sleeves = {"cex_dex_paper": _sleeve(calm), "micro_alpha_paper": _sleeve(wild)}
    policy = StatisticalPolicy(
        method="risk_parity",
        selection=SleeveSelection(allowed=("cex_dex_paper", "micro_alpha_paper")),
        active_budget=0.30,
        max_sleeve_weight=0.30,
    )
    weights, _ = policy.allocate(sleeves, _base(), tier0_apr_pct=4.0)
    ratio = weights["cex_dex_paper"] / weights["micro_alpha_paper"]
    expected = np.std(wild, ddof=1) / np.std(calm, ddof=1)
    assert ratio == pytest.approx(expected, rel=1e-6)
    assert weights["cex_dex_paper"] + weights["micro_alpha_paper"] == pytest.approx(0.30)


def test_active_part_shrinks_to_keep_the_tier0_floor() -> None:
    sleeves = {k: _sleeve([0.001, 0.0011, 0.0009] * 5) for k in V1_SLEEVES}
    policy = StatisticalPolicy(
        method="risk_parity",
        selection=SleeveSelection(allowed=tuple(V1_SLEEVES)),
        core=(("hyperevm_yield_stack", 0.60),),
        active_budget=0.40,
        max_sleeve_weight=0.40,
    )
    weights, record = policy.allocate(sleeves, _base(), tier0_apr_pct=4.0, min_tier0_weight=0.10)
    assert weights[RESERVE] == pytest.approx(0.10)
    assert record["active_scale"] == pytest.approx(0.75)


def test_selection_filters_on_sharpe_and_drawdown_only_after_min_track() -> None:
    losing = _sleeve([-0.002] * 20)
    young = _sleeve([-0.002] * 3)
    selection = SleeveSelection(min_track_days=10, min_sharpe=0.0, max_drawdown_pct=50.0)
    assert selection.rejects("cex_dex_paper", losing, tier0_apr_pct=4.0) == "sharpe_below_min"
    assert selection.rejects("cex_dex_paper", young, tier0_apr_pct=4.0) is None
    deep = SleeveSelection(max_drawdown_pct=1.0)
    assert deep.rejects("cex_dex_paper", _sleeve([0.01, -0.03, 0.01, 0.01]), tier0_apr_pct=0.0) == "drawdown_above_max"
    stats = track_stats(np.asarray([0.01, -0.03, 0.01]), tier0_apr_pct=0.0)
    assert stats["max_drawdown_pct"] == pytest.approx(3.0)


def test_evidence_portfolio_never_funds_sleeves_outside_its_selection() -> None:
    sleeves = {k: _sleeve([0.002] * 20) for k in [*V1_SLEEVES, "crisis_cta", "stat_arb_paper"]}
    base = {**_base(), "stat_arb_paper": 0.05}
    policy = EvidencePortfolioPolicy(selection=SleeveSelection(allowed=tuple(V1_SLEEVES)))
    weights, record = policy.allocate(sleeves, base, tier0_apr_pct=4.0, min_tier0_weight=0.10)
    assert weights["crisis_cta"] == 0.0 and weights["stat_arb_paper"] == 0.0
    assert set(record["dropped_by_selection"]) == {"crisis_cta", "stat_arb_paper"}
    assert any(weights[k] > 0 for k in V1_SLEEVES)
    assert sum(weights.values()) == pytest.approx(1.0)


# --- runner and comparison page --------------------------------------------------------------------


def _seed(root: Path) -> None:
    write_json_atomic(
        root / "hl_cex_dex_paper/state.json",
        {
            "equity_usd": 100000,
            "cum_costs_usd": 40,
            "positions": {"BTC": {"hl_notional_usd": 30000, "cex_notional_usd": 30000, "hl_sign": -1}},
        },
    )
    write_json_atomic(
        root / "hl_xs_funding_shock_paper/state.json",
        {"equity_usd": 60000, "cum_costs_usd": 15, "positions": {"ETH": {"signed_notional_usd": -9000}}},
    )


def _tree(directory: Path) -> dict[str, bytes]:
    return {str(p.relative_to(directory)): p.read_bytes() for p in sorted(directory.rglob("*")) if p.is_file()}


def _specs(tmp_path: Path) -> list:
    folder = tmp_path / "config" / "portfolios"
    folder.mkdir(parents=True)
    for name in ("autopilot", "evidence", "max_sharpe", "risk_parity"):
        (folder / f"{name}.yaml").write_bytes((REPO_CONFIG / "portfolios" / f"{name}.yaml").read_bytes())
    return load_portfolio_specs(tmp_path / "config")


def test_portfolios_tick_in_their_own_ledgers_on_the_fund_snapshot(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "paper"
    _seed(root)
    cfg = live_fund_config()
    specs = _specs(tmp_path)
    for hour in range(3):
        now = T0 + hour * 3_600_000
        # The fund's own tick fills this snapshot from the network; a fixed one stands in here.
        market = {k: dict(v) for k, v in MARKET.items()}
        res = run_autopilot_tick(
            data_root=root, cfg=cfg, now_ms=now, risk_policy=primary_policy(REPO_CONFIG), market_snapshot=dict(market)
        )
        fund_before = _tree(root / "hl_autopilot")
        out = run_portfolio_ticks(root, cfg, market, specs, now_ms=res["state"]["last_tick_ms"])
        # Portfolios never write into the live fund's ledger.
        assert _tree(root / "hl_autopilot") == fund_before
        assert set(out) == {"evidence", "max_sharpe"}  # primary and disabled portfolios are skipped
        assert all(r["status"] == "ok" for r in out.values()), out
    for pid in ("evidence", "max_sharpe"):
        state = read_json_safe(root / "hl_portfolios" / pid / "state.json")
        assert state is not None
        assert state["last_tick_ms"] == T0 + 2 * 3_600_000
        assert state["starting_capital_usd"] == cfg.starting_capital_usd
        assert len(pd.read_parquet(root / "hl_portfolios" / pid / "ticks.parquet")) == 3
        assert state["actual_weights"].get("crisis_cta", 0.0) == 0.0
    assert not (root / "hl_portfolios" / "risk_parity").exists()
    last_run = read_json_safe(root / "hl_portfolios" / "last_run.json")
    assert last_run is not None and last_run["ts_ms"] == T0 + 2 * 3_600_000
    summary = fund_portfolios_summary(root)
    assert summary is not None and summary["last_run_ms"] == T0 + 2 * 3_600_000
    assert set(summary["portfolios"]) == {"evidence", "max_sharpe"}
    for row in summary["portfolios"].values():
        assert row["status"] == "ok" and row["last_tick_ms"] == T0 + 2 * 3_600_000
        assert row["net_equity_usd"] and row["net_equity_usd"] > 0.0
        assert row["below_hwm_pct"] is not None and row["below_hwm_pct"] <= 0.0

    from hl_quant.autopilot.portfolios import promotion

    gate_inputs: list[tuple[int, int]] = []
    real_gate = promotion.promotion_gate

    def spy_gate(candidate, primary, **kwargs):
        gate_inputs.append((len(candidate), len(primary)))
        return real_gate(candidate, primary, **kwargs)

    monkeypatch.setattr(promotion, "promotion_gate", spy_gate)
    payload = build_portfolio_compare_payload(root, analytics={}, portfolio_specs=specs)
    # Each virtual portfolio's ledger is scored against the live fund's own (3 ticks each).
    assert gate_inputs == [(3, 3), (3, 3)]
    by_id = {p["id"]: p for p in payload["portfolios"]}
    row = by_id["pf_max_sharpe"]
    assert row["group"] == "fund" and row["allocator"] == "max_sharpe" and row["status"] == "running"
    assert row["starting_capital_usd"] == cfg.starting_capital_usd
    assert row["curve"] and row["curve"]["dates"]
    assert by_id["pf_evidence"]["allocator"] == "evidence"
    assert "pf_risk_parity" not in by_id
    # Three hourly ticks on one day: no completed day yet, the gate is collecting and never ready.
    for pid in ("pf_max_sharpe", "pf_evidence"):
        gate = by_id[pid]["promotion"]
        assert gate["baseline"] == "autopilot" and gate["days"] == 0
        assert gate["ready"] is False and gate["blockers"] == ["collecting"]


def test_one_failing_portfolio_does_not_stop_the_others(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "paper"
    _seed(root)
    cfg = live_fund_config()
    specs = _specs(tmp_path)
    from hl_quant.autopilot.portfolios import runner

    real = runner.run_autopilot_tick

    def flaky(**kwargs):
        if kwargs["state_dir"].name == "evidence":
            raise RuntimeError("boom")
        return real(**kwargs)

    monkeypatch.setattr(runner, "run_autopilot_tick", flaky)
    out = run_portfolio_ticks(root, cfg, {k: dict(v) for k, v in MARKET.items()}, specs, now_ms=T0)
    assert out["evidence"] == {"status": "failed", "error": "RuntimeError"}
    assert out["max_sharpe"]["status"] == "ok"
    # The failure is visible in /metrics next to the healthy portfolio.
    summary = fund_portfolios_summary(root)
    text = render_prometheus_metrics(
        {"fund_portfolios": summary}, now_utc=datetime.fromtimestamp(T0 / 1000 + 600, tz=timezone.utc)
    )
    assert 'hl_fund_portfolio_tick_ok{portfolio_id="evidence"} 0' in text
    assert 'hl_fund_portfolio_tick_ok{portfolio_id="max_sharpe"} 1' in text
    assert 'hl_fund_portfolio_last_tick_age_seconds{portfolio_id="max_sharpe"} 600' in text
    assert "hl_fund_portfolios_last_run_age_seconds 600" in text
    with pytest.raises(ValueError):
        run_portfolio_ticks(root, cfg, {}, specs, now_ms=T0)


def test_portfolio_files_go_through_the_shared_config_validator(tmp_path: Path) -> None:
    folder = tmp_path / "portfolios"
    folder.mkdir()
    doc = yaml.safe_load((REPO_CONFIG / "portfolios" / "evidence.yaml").read_text(encoding="utf-8"))
    (folder / "evidence.yaml").write_text(yaml.safe_dump({**doc, "private_key": "x"}), encoding="utf-8")
    with pytest.raises(PortfolioConfigError, match="security_protected_config_key"):
        load_portfolio_specs(tmp_path)
    (folder / "evidence.yaml").write_text("- not a mapping\n", encoding="utf-8")
    with pytest.raises(PortfolioConfigError, match="mapping"):
        load_portfolio_specs(tmp_path)


def test_no_summary_before_the_first_portfolio_run(tmp_path: Path) -> None:
    assert fund_portfolios_summary(tmp_path) is None
    assert "hl_fund_portfolio" not in render_prometheus_metrics({"fund_portfolios": None})


def test_portfolio_run_invalidates_the_api_cache() -> None:
    from hl_quant.api.app import _BATCH_EXTRA_CACHE_PATHS

    assert "hl_portfolios/last_run.json" in _BATCH_EXTRA_CACHE_PATHS


def test_broken_portfolio_config_hides_only_the_virtual_portfolios(tmp_path: Path, monkeypatch) -> None:
    from hl_quant import hl_portfolio_compare as compare

    folder = tmp_path / "portfolios"
    folder.mkdir()
    (folder / "x.yaml").write_text("id: 5\n", encoding="utf-8")
    monkeypatch.setattr(compare, "CONFIG_ROOT", tmp_path)
    payload = compare.build_portfolio_compare_payload(tmp_path, analytics={})
    assert payload["portfolios"] == []


def _ticked_root(tmp_path: Path) -> tuple[Path, list]:
    root = tmp_path / "paper"
    _seed(root)
    cfg = live_fund_config()
    specs = _specs(tmp_path)
    for hour in range(3):
        now = T0 + hour * 3_600_000
        market = {k: dict(v) for k, v in MARKET.items()}
        res = run_autopilot_tick(
            data_root=root, cfg=cfg, now_ms=now, risk_policy=primary_policy(REPO_CONFIG), market_snapshot=dict(market)
        )
        run_portfolio_ticks(root, cfg, market, specs, now_ms=res["state"]["last_tick_ms"])
    return root, specs


def test_worker_writes_the_performance_snapshot_the_api_reads(tmp_path: Path, monkeypatch) -> None:
    from hl_quant import hl_portfolio_compare as compare

    root, specs = _ticked_root(tmp_path)
    for pid in ("evidence", "max_sharpe"):
        perf = read_json_safe(root / "hl_portfolios" / pid / "performance.json")
        assert perf is not None and perf["last_tick_ms"] == T0 + 2 * 3_600_000
        assert perf["row"]["id"] == f"pf_{pid}" and perf["curve"]["dates"]
    computed = build_portfolio_compare_payload(root, analytics={}, portfolio_specs=specs)

    # With fresh snapshots the request computes nothing.
    def _boom(*_a, **_kw):
        raise AssertionError("computed on request")

    monkeypatch.setattr(compare, "virtual_performance", _boom)
    stored = build_portfolio_compare_payload(root, analytics={}, portfolio_specs=specs)
    pick = lambda payload: {p["id"]: (p["return_pct"], p["curve"]) for p in payload["portfolios"]}  # noqa: E731
    assert pick(stored) == pick(computed)

    # A snapshot from an older tick is ignored and the row is computed again.
    monkeypatch.undo()
    perf_path = root / "hl_portfolios" / "evidence" / "performance.json"
    stale = read_json_safe(perf_path)
    write_json_atomic(perf_path, {**stale, "last_tick_ms": T0, "row": {**stale["row"], "name": "stale"}})
    again = {p["id"]: p for p in build_portfolio_compare_payload(root, analytics={}, portfolio_specs=specs)["portfolios"]}
    assert again["pf_evidence"]["name"] != "stale"


def test_portfolio_detail_route_serves_every_fund_portfolio(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from hl_quant import hl_portfolio_compare as compare
    from hl_quant.api.app import create_app

    root, specs = _ticked_root(tmp_path)
    write_json_atomic(
        root / "hl_portfolios" / "max_sharpe" / "risk_watch.json",
        {"ts_ms": T0, "budget": {"mode": "normal"}, "price_checkpoints": {"x": {"BTC": 1.0}}},
    )
    monkeypatch.setattr(compare, "_load_specs", lambda _root: specs)
    client = TestClient(create_app(data_root=root, warmup=False))
    resp = client.get("/api/v1/portfolios/pf_max_sharpe")
    assert resp.status_code == 200
    body = resp.json()
    assert body["portfolio_id"] == "max_sharpe" and body["is_primary"] is False
    assert body["spec"]["allocator"] == "max_sharpe" and isinstance(body["spec"]["limits"], dict)
    assert body["row"]["id"] == "pf_max_sharpe" and body["row"]["curve"]
    assert body["state"]["last_tick_ms"] == T0 + 2 * 3_600_000
    assert len(body["ticks"]) == 3
    assert body["risk_watch"] == {"ts_ms": T0, "budget": {"mode": "normal"}}  # fallback prices stay private
    primary = client.get("/api/v1/portfolios/autopilot")
    assert primary.status_code == 200 and primary.json()["is_primary"] is True
    for missing in ("pf_risk_parity", "pf_nope", "xs_funding_vr_paper", "pf_..%2Fhl_autopilot"):
        assert client.get(f"/api/v1/portfolios/{missing}").status_code == 404, missing
    # The live overlay route keeps its own path.
    assert client.get("/api/v1/portfolios/live").status_code == 200


def test_v5_target_30_respects_safety_ceilings_and_unlocks_overlay_and_ortho_collateral() -> None:
    """Shadow V5 stays within SAFETY_CEILINGS, unlocks 25% overlay with override_config_caps, and includes 6 ortho sleeves."""
    from hl_quant.autopilot.config import PORTABLE_ALPHA_ELIGIBLE_SLEEVES, AutopilotConfig
    from hl_quant.autopilot.risk_budget import SAFETY_CEILINGS, PaperRiskPolicy
    from hl_quant.hl_capital_efficiency import CEX_MARGIN_SLEEVES, HYPERCORE_MARGIN_SLEEVES

    specs = {s.id: s for s in load_portfolio_specs(REPO_CONFIG)}
    v5 = specs["v5_target_30"]
    assert v5.enabled and not v5.is_primary and v5.policy is not None
    assert v5.policy.portable_alpha_overlay_cap == pytest.approx(0.25)
    assert v5.policy.portable_alpha_overlay_cap <= SAFETY_CEILINGS["portable_alpha_overlay_cap"]
    assert v5.policy.freeze_loss <= SAFETY_CEILINGS["freeze_loss"]
    assert v5.policy.defensive_loss <= SAFETY_CEILINGS["defensive_loss"]
    assert v5.policy.defensive_drawdown <= SAFETY_CEILINGS["defensive_drawdown"]
    assert v5.policy.sleeve_dd_scale <= SAFETY_CEILINGS["sleeve_dd_scale"]

    base_cfg = AutopilotConfig(max_portable_alpha_overlay_weight=0.15)
    unlocked = v5.policy.configure(base_cfg)
    assert unlocked.enable_portable_alpha_overlay is True
    assert unlocked.max_portable_alpha_overlay_weight == pytest.approx(0.25)

    tight = PaperRiskPolicy(portable_alpha_overlay_cap=0.25, override_config_caps=False).configure(base_cfg)
    assert tight.max_portable_alpha_overlay_weight == pytest.approx(0.15)

    ortho = {
        "options_vrp_paper",
        "hip3_equity_rv_paper",
        "hip3_tradfi_mm_paper",
        "cex_dex_basis_paper",
        "crowding_fade_paper",
        "hlp_flow_liq_paper",
    }
    assert ortho.issubset(set(PORTABLE_ALPHA_ELIGIBLE_SLEEVES))
    assert ortho.issubset(HYPERCORE_MARGIN_SLEEVES | CEX_MARGIN_SLEEVES)


def test_primary_v5_live_graduated_blocks_shadow_pap_in_physical_and_overlay() -> None:
    """Primary v5_live_graduated gives 0% physical and 0% overlay to shadow PAP, even with a 25% overlay cap."""
    from hl_quant.autopilot.config import AutopilotConfig
    from hl_quant.autopilot.portable_alpha import compute_portable_alpha_overlay
    from hl_quant.autopilot.portfolios.allocators import VolTargetSharpePolicy

    policy = primary_policy(REPO_CONFIG)
    assert isinstance(policy, VolTargetSharpePolicy)
    assert policy.name == "v5_live_graduated"
    assert policy.allow_shadow_sleeves is False
    assert policy.portable_alpha_overlay_cap == 0.0
    cfg = replace(policy, portable_alpha_overlay_cap=0.25).configure(AutopilotConfig())
    assert "promoted_alpha_pool_paper" not in dict(cfg.fixed_sleeve_caps)
    assert cfg.max_portable_alpha_overlay_weight == pytest.approx(0.25)
    assert cfg.portable_alpha_target_port_vol_pct >= policy.target_ann_vol_pct
    assert cfg.portable_alpha_max_single_sleeve_weight >= 0.12
    assert cfg.portable_alpha_zero_netting_margin_cap >= 0.55

    sleeves = {
        "hyperevm_yield_stack": {"active": True},
        "tier0_lending_reserve": {"active": True},
        "cex_dex_paper": {"active": True, "equity_usd": 100_850.0, "starting_capital_usd": 100_000.0, "closed_pairs_count": 30},
        "micro_alpha_paper": {"active": True, "equity_usd": 25_200.0, "starting_capital_usd": 25_000.0, "closed_trades_count": 20},
        "xs_funding_shock_paper": {"active": True, "equity_usd": 55_000.0, "starting_capital_usd": 50_000.0},  # not in the fund
        "xs_funding_vr_paper": {"active": True, "equity_usd": 54_000.0, "starting_capital_usd": 50_000.0},
        "xs_clv_pressure_paper": {"active": True, "equity_usd": 52_500.0, "starting_capital_usd": 50_000.0},
        "promoted_alpha_pool_paper": {
            "active": True,
            "equity_usd": 49_600.0,
            "starting_capital_usd": 50_000.0,
            "active_models": 55,
            "pool_tick_metrics": {"integrity_ok": True, "active_models": 55, "live_hours": 120.0},
        },
    }
    base = {k: 0.0 for k in sleeves}
    weights, rec = policy.allocate(sleeves, base, tier0_apr_pct=4.5, min_tier0_weight=0.05)
    assert weights.get("promoted_alpha_pool_paper", 0.0) == 0.0
    assert weights.get("spot_perp_paper", 0.0) == 0.0
    assert rec["dropped_by_selection"].get("promoted_alpha_pool_paper") == "graduation_shadow"
    assert weights["xs_funding_shock_paper"] == 0.0
    assert weights["xs_funding_vr_paper"] > 0.0 and weights["cex_dex_paper"] > 0.0

    # Even if someone passes a nonzero PAP weight into Portable Alpha Overlay, shadow PAP is blocked.
    alloc_usd = {k: v * 250_000.0 for k, v in {**weights, "promoted_alpha_pool_paper": 0.25}.items()}
    ov = compute_portable_alpha_overlay(
        alloc_usd,
        sleeves,
        portfolio_nav_usd=250_000.0,
        cfg=cfg,
        tier0_apr_pct=4.5,
    )
    assert (ov.get("overlay_weights") or {}).get("promoted_alpha_pool_paper", 0.0) == 0.0


def test_v3_lab_uses_the_same_snapshot_but_separate_paper_ledgers(tmp_path: Path) -> None:
    root = tmp_path / "paper"
    _seed(root)
    specs = [s for s in load_portfolio_specs(REPO_CONFIG) if s.id.startswith("lab_v3_")]
    out = run_portfolio_ticks(root, AutopilotConfig(), MARKET, specs, now_ms=T0)
    assert set(out) == {"lab_v3_control", "lab_v3_half_overlay", "lab_v3_funding_vr"}
    assert all(r["status"] == "ok" for r in out.values()), out
    assert not (root / "hl_autopilot").exists()
    for spec in specs:
        ticks = pd.read_parquet(spec.state_dir(root) / "ticks.parquet")
        assert ticks.tick_ms.tolist() == [T0]


@pytest.mark.parametrize("total,overlay,expected", [(10., 3., 10.), (3., 3., 3.), (None, 3., 3.), (10., None, 10.)])
def test_overlay_is_included_once_in_daily_and_whole_track_cost_stress(total, overlay, expected) -> None:
    from hl_quant.autopilot.portfolios.excess import daily_excess, track_totals

    ticks = pd.DataFrame({
        "tick_ms": [T0 + i * 3_600_000 for i in range(49)],
        "net_equity_usd": 1000.,
        "rebalance_cost_usd": [0.] * 24 + [total] + [0.] * 24,
        "overlay_rebal_cost_usd": [0.] * 24 + [overlay] + [0.] * 24,
    })
    assert daily_excess(ticks)[T0 // DAY_MS + 1]["cost"] == pytest.approx(expected / 1000.)
    assert track_totals(ticks, 1000.)["fund_costs_usd"] == expected


def test_funding_study_isolated_and_public(tmp_path: Path) -> None:
    root = tmp_path / "paper"
    _seed(root)
    specs = {s.id: s for s in load_portfolio_specs(REPO_CONFIG) if s.id in FUNDING_ARMS}
    assert set(specs) == set(FUNDING_ARMS)
    for pid, (vr, shock, pool, reserve) in zip(FUNDING_ARMS, [
        (0, 0, .35, .05), (.025, 0, .325, .05), (.05, 0, .30, .05),
        (.07, 0, .28, .05), (.05, .02, .28, .05), (0, 0, .28, .12),
    ], strict=True):
        policy = specs[pid].policy
        assert isinstance(policy, FixedTargetPolicy)
        weights = policy.target_map()
        assert sum(weights.values()) == pytest.approx(1)
        assert [weights.get(k, 0) for k in (
            "xs_funding_vr_paper", "xs_funding_shock_paper", "promoted_alpha_pool_paper", "tier0_lending_reserve",
            "hyperevm_yield_stack", "cex_dex_paper", "micro_alpha_paper"
        )] == [vr, shock, pool, reserve, .40, .15, .05]
    out = run_portfolio_ticks(root, AutopilotConfig(), MARKET, list(specs.values()), now_ms=T0)
    assert all(r["status"] == "ok" for r in out.values()), out
    assert not (root / "hl_autopilot").exists()
    assert not (root / "hl_portfolios/v3_lab.json").exists()
    report = public_study(root)
    assert report and report["complete"] and report["days"] == 0 and set(report["current"]) == set(specs)
    assert not report["comparisons"]
    payload = build_portfolio_compare_payload(root, analytics={}, portfolio_specs=list(specs.values()))
    assert payload["funding_study"] == report
    assert report["current"]["funding_control"]["net_equity_usd"] > 240_000
    write_json_atomic(root / "hl_portfolios/funding_study.json", {"error": "private", "days": 1, "current": {"foo": 1}})
    assert public_study(root) == {"days": 1, "current": {}, "min_days": 30}


def test_v5_study_arms_differ_from_their_control_only_in_xs(tmp_path: Path) -> None:
    from hl_quant.autopilot.portfolios.allocators import VolTargetSharpePolicy

    specs = {s.id: s for s in load_portfolio_specs(REPO_CONFIG) if s.id in V5_ARMS}
    assert set(specs) == set(V5_ARMS)
    live = specs["v5_study_control"].policy
    assert isinstance(live, VolTargetSharpePolicy)
    # The study compares sizes of XS under one rule. The live fund has since tightened that rule.
    fund = primary_policy(REPO_CONFIG)
    changed = {f.name for f in fields(live) if getattr(live, f.name) != getattr(fund, f.name)}
    assert changed == {
        "name",
        "xs_cap",
        "coin_risk_cap",
        "target_ann_vol_pct",
        "limit_holdings_vol",
        "micro_alpha_unproven_cap_weight",
        "evidence_full_t",
        "selection",  # the live fund no longer holds Funding Shock
        "prior_weights",
    }
    xs = {"xs_funding_shock_paper", "xs_funding_vr_paper", "xs_clv_pressure_paper"}

    def _without(sleeves: set[str], **changes):
        return replace(
            live,
            selection=SleeveSelection(allowed=tuple(k for k in live.selection.allowed if k not in sleeves)),
            prior_weights=tuple((k, w) for k, w in live.prior_weights if k not in sleeves),
            **changes,
        )

    assert specs["v5_study_half_xs"].policy == replace(live, name="v5_study_half_xs", xs_cap=0.18)
    assert specs["v5_study_no_shock"].policy == _without({"xs_funding_shock_paper"}, name="v5_study_no_shock")
    assert specs["v5_study_no_xs"].policy == _without(xs, name="v5_study_no_xs", active_budget=0.20)

    root = tmp_path / "paper"
    _seed(root)
    out = run_portfolio_ticks(root, AutopilotConfig(), MARKET, list(specs.values()), now_ms=T0)
    assert all(r["status"] == "ok" for r in out.values()), out
    assert public_study(root) is None  # the funding study needs its own arms
    report = public_study(root, "v5_study")
    assert report and report["complete"] and set(report["current"]) == set(specs)
    assert all(report["current"]["v5_study_no_xs"]["effective_pct"][k] == 0 for k in xs)
    payload = build_portfolio_compare_payload(root, analytics={}, portfolio_specs=list(specs.values()))
    assert payload["v5_study"] == report and "funding_study" not in payload


def test_dec30_study_isolated_synchronised_and_replay_safe(tmp_path: Path) -> None:
    from hl_quant.autopilot.portfolios.allocators import VolTargetSharpePolicy

    ids = V5_DEC30_ARMS
    specs = {s.id: s for s in load_portfolio_specs(REPO_CONFIG) if s.id in ids}
    control = specs[ids[0]].policy
    assert isinstance(control, VolTargetSharpePolicy)
    # The study keeps its frozen control while the live fund moves on.
    assert control == replace(dec30_policy(), name=ids[0])
    assert control.target_ann_vol_pct == 4 and control.xs_cap == 0.20 and control.limit_holdings_vol
    assert specs[ids[2]].policy == replace(control, name=ids[2], xs_cap=0.10)
    exclusions = {ids[1]: "xs_funding_shock_paper", ids[3]: "xs_clv_pressure_paper"}
    for pid, excluded in exclusions.items():
        assert specs[pid].policy == replace(
            control,
            name=pid,
            selection=SleeveSelection(allowed=tuple(k for k in control.selection.allowed if k != excluded)),
            prior_weights=tuple((k, w) for k, w in control.prior_weights if k != excluded),
        )
    root = tmp_path / "paper"
    _seed(root)
    for spec in specs.values():
        assert spec.enabled and not spec.is_primary and spec.cohort is None and spec.capital_usd == 250_000
    for expected in ("ok", "duplicate_tick_skipped"):
        out = run_portfolio_ticks(root, AutopilotConfig(), MARKET, list(specs.values()), now_ms=T0)
        assert {r["status"] for r in out.values()} == {expected}
        assert {r["last_tick_ms"] for r in out.values()} == {T0}
    assert not (root / "hl_autopilot").exists()
    assert public_study(root, "v5_study") is None
    report = public_study(root, "v5_dec30_study")
    assert report and report["complete"] and set(report["current"]) == set(ids)
    assert report["days"] == 0 and not report["comparisons"]
    for pid, excluded in exclusions.items():
        assert report["current"][pid]["effective_pct"][excluded] == 0
    payload = build_portfolio_compare_payload(root, analytics={}, portfolio_specs=list(specs.values()))
    assert payload["v5_dec30_study"] == report
