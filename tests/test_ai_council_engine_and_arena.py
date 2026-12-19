"""Tests for 3-stage Council, Median Blend, AiDecisionPolicy fail-safe, ai_arena cohort, and Arena payload."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hl_quant.autopilot.ai_council import (
    QuantToolset,
    build_fund_state_packet,
    evidence_baseline,
    fixed_baseline,
    max_sharpe_baseline,
    risk_parity_baseline,
)
from hl_quant.autopilot.ai_council.arena_view import build_ai_arena_payload
from hl_quant.autopilot.ai_council.council import run_median_blend, run_solo, run_three_stage_council
from hl_quant.autopilot.ai_council.providers import LLMCallResult, ToolCallRecord
from hl_quant.autopilot.ai_council.worker import run_ai_council_tick
from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.portfolios import load_portfolio_specs
from hl_quant.autopilot.portfolios.allocators import AiDecisionPolicy, SleeveSelection
from hl_quant.autopilot.portfolios.cohort import AI_ARENA_COHORT, cohort_arms
from hl_quant.autopilot.portfolios.runner import write_tick_snapshot
from hl_quant.autopilot.risk_budget import NEUTRAL
from hl_quant.common.io import write_json_atomic

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config"


class _FakeLLMClient:
    def __init__(self, provider: str, model: str, payload: dict, *, error: str | None = None) -> None:
        self.provider = provider
        self.model = model
        self._payload = payload
        self._error = error

    def generate_with_tools(
        self, *, system_prompt: str, user_prompt: str, toolset: QuantToolset, max_rounds: int = 6
    ) -> LLMCallResult:
        if self._error:
            return LLMCallResult(provider=self.provider, model=self.model, content="", error=self._error)
        sim = toolset.simulate_allocation(self._payload.get("target_weights", {}))
        return LLMCallResult(
            provider=self.provider,
            model=self.model,
            content=json.dumps(self._payload),
            parsed_json=self._payload,
            tool_calls=[ToolCallRecord(name="simulate_allocation", arguments={}, result_summary={"valid": sim["valid"]})],
            latency_ms=42,
            input_tokens=1000,
            output_tokens=200,
            estimated_cost_usd=0.004,
        )


def _packet():
    sleeves = {
        "hyperevm_yield_stack": {"apr_pct": 14.0, "full_returns": [0.0004] * 30, "full_returns_dt_hours": [24.0] * 30},
        "tier0_lending_reserve": {"apr_pct": 4.5, "full_returns": [0.00012] * 30, "full_returns_dt_hours": [24.0] * 30},
        "cex_dex_paper": {"apr_pct": 15.0, "full_returns": [0.00045] * 30, "full_returns_dt_hours": [24.0] * 30},
        "promoted_alpha_pool_paper": {"apr_pct": 24.0, "full_returns": [0.0008] * 30, "full_returns_dt_hours": [24.0] * 30},
        "micro_alpha_paper": {"apr_pct": 6.0, "full_returns": [0.00016] * 30, "full_returns_dt_hours": [24.0] * 30},
    }
    state = {
        "net_equity_usd": 250_000.0,
        "actual_weights": {
            "hyperevm_yield_stack": 0.45,
            "tier0_lending_reserve": 0.15,
            "cex_dex_paper": 0.15,
            "promoted_alpha_pool_paper": 0.20,
            "micro_alpha_paper": 0.05,
        },
    }
    return build_fund_state_packet(
        sleeves=sleeves,
        state=state,
        cfg=AutopilotConfig(max_yield_stack_weight=0.45),
        policy=NEUTRAL,
        ts_ms=1_765_021_600_000,
    )


def test_repo_loads_all_twelve_ai_arena_arms() -> None:
    specs = load_portfolio_specs(REPO_CONFIG)
    arms = cohort_arms(specs, AI_ARENA_COHORT)
    assert list(arms) == list("ABCDEFGHIJKL")
    assert arms["A"].id == "arena_fixed_v2"
    assert arms["E"].id == "arena_llm_gemini"
    assert isinstance(arms["E"].policy, AiDecisionPolicy)
    assert arms["E"].policy.model_id == "gemini:gemini-4-neon@high"
    assert isinstance(arms["F"].policy, AiDecisionPolicy)
    assert arms["F"].policy.model_id == "claude:claude-opus-5-5"
    assert isinstance(arms["G"].policy, AiDecisionPolicy)
    assert arms["G"].policy.model_id == "gpt:gpt-6.3-astra@xhigh"
    assert arms["H"].id == "arena_ensemble_median"
    assert arms["I"].id == "arena_council_3stage_6h"
    assert arms["J"].id == "arena_council_3stage_12h"
    assert isinstance(arms["I"].policy, AiDecisionPolicy)
    assert isinstance(arms["J"].policy, AiDecisionPolicy)
    expected_stages = (
        "gpt:gpt-6.3-astra@xhigh",
        "gemini:gemini-4-neon@high",
        "claude:claude-opus-5-5",
    )
    assert arms["I"].policy.stage_models == expected_stages
    assert arms["J"].policy.stage_models == expected_stages
    assert arms["K"].id == "arena_llm_gemini_helium"
    assert isinstance(arms["K"].policy, AiDecisionPolicy)
    assert arms["K"].policy.model_id == "gemini:gemini-4-helium@high"
    assert arms["L"].id == "arena_ai_champion"
    assert isinstance(arms["L"].policy, AiDecisionPolicy)
    assert arms["L"].policy.strategy_kind == "champion"
    assert arms["L"].policy.bounded_tilt_max == pytest.approx(0.12)


def test_solo_median_and_three_stage_council_with_asymmetry_rule() -> None:
    pkt = _packet()
    hold_w = {s.sleeve_id: s.current_weight for s in pkt.sleeves}
    rebal_w = {
        "hyperevm_yield_stack": 0.45,
        "tier0_lending_reserve": 0.15,
        "cex_dex_paper": 0.15,
        "promoted_alpha_pool_paper": 0.23,
        "micro_alpha_paper": 0.02,
    }
    c1 = _FakeLLMClient("gemini", "gemini-test", {"action": "REBALANCE", "target_weights": rebal_w, "confidence": 0.8})
    c2 = _FakeLLMClient("claude", "claude-test", {"action": "HOLD", "target_weights": hold_w, "confidence": 0.7})
    c3 = _FakeLLMClient("gpt", "gpt-test", {"action": "REBALANCE", "target_weights": rebal_w, "confidence": 0.75})

    s1 = run_solo(pkt, c1, role_name="gemini")
    s2 = run_solo(pkt, c2, role_name="claude")
    s3 = run_solo(pkt, c3, role_name="gpt")
    assert s1.safety_passed and s2.safety_passed and s3.safety_passed

    med = run_median_blend(pkt, [s1, s2, s3])
    assert med.safety_passed is True
    assert sum(med.final_decision.target_weights.values()) == pytest.approx(1.0, abs=1e-4)

    # Council with tiny edge gets held by asymmetry rule or passes cleanly.
    council = run_three_stage_council(pkt, c1, c2, c3)
    assert len(council.stages) == 3
    assert council.safety_passed is True
    assert council.total_cost_usd > 0.0

    # Provider error fails safely to HOLD
    bad_cli = _FakeLLMClient("gpt", "gpt-test", {}, error="TimeoutError")
    fb = run_solo(pkt, bad_cli, role_name="gpt")
    assert fb.final_decision.action == "HOLD"
    assert fb.fallback_reason == "provider_error:TimeoutError"


def test_ai_decision_policy_fail_safe_hold_last_good(tmp_path: Path) -> None:
    policy = AiDecisionPolicy(
        name="arena_llm_gemini",
        portfolio_id="arena_llm_gemini",
        strategy_kind="solo",
        model_id="gemini",
        selection=SleeveSelection(allowed=("cex_dex_paper", "promoted_alpha_pool_paper")),
    )
    base = {"hyperevm_yield_stack": 0.45, "tier0_lending_reserve": 0.15, "cex_dex_paper": 0.20, "promoted_alpha_pool_paper": 0.20}
    sleeves = {k: {"active": True} for k in base}

    # Missing decision file -> hold-last-good
    w, rec = policy.allocate(sleeves, base, tier0_apr_pct=4.5, min_tier0_weight=0.05, data_root=tmp_path, now_ms=10_000, current_weights=base)
    assert rec["fallback_reason"] == "decision_missing"
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-6)

    # Expired decision file -> hold-last-good
    dec_path = tmp_path / "hl_ai_council" / "decisions" / "arena_llm_gemini" / "latest.json"
    write_json_atomic(dec_path, {"valid_until_ms": 5_000, "weights": base, "action": "REBALANCE"})
    _w2, rec2 = policy.allocate(sleeves, base, tier0_apr_pct=4.5, min_tier0_weight=0.05, data_root=tmp_path, now_ms=10_000, current_weights=base)
    assert rec2["fallback_reason"] == "decision_expired"

    # Valid decision -> accepted
    write_json_atomic(dec_path, {"valid_until_ms": 20_000, "weights": base, "action": "REBALANCE", "packet_hash": "abc"})
    w3, rec3 = policy.allocate(sleeves, base, tier0_apr_pct=4.5, min_tier0_weight=0.05, data_root=tmp_path, now_ms=10_000, current_weights=base)
    assert rec3["fallback_reason"] is None
    assert w3["promoted_alpha_pool_paper"] == pytest.approx(0.20, abs=1e-4)


def test_worker_tick_and_arena_view_payload(tmp_path: Path) -> None:
    now_ms = 1_765_021_600_000
    market = {"closes": {"BTC": [100.0] * 75}, "mids": {"BTC": 100.0}, "funding": {}}
    write_tick_snapshot(tmp_path, ts_ms=now_ms, market=market, cfg=AutopilotConfig())
    write_json_atomic(
        tmp_path / "hl_autopilot" / "state.json",
        {"net_equity_usd": 250_000.0, "actual_weights": {"tier0_lending_reserve": 1.0}},
    )

    out = run_ai_council_tick(tmp_path, config_root=REPO_CONFIG, now_ms=now_ms, clients={})
    assert out["status"] == "no_keys_episode_recorded"
    assert Path(out["episode_path"]).is_file()

    specs = load_portfolio_specs(REPO_CONFIG)
    payload = build_ai_arena_payload(tmp_path, [], specs)
    assert payload is not None
    assert payload["episodes_recorded"] == 1
    assert len(payload["participants"]) == 12
    by_id = {p["id"]: p for p in payload["participants"]}
    assert by_id["arena_fixed_v2"]["model_label"] == "Fixed V2 (static)"
    assert by_id["arena_llm_gpt"]["model_label"] == "gpt-6.3-astra@xhigh"
    assert by_id["arena_llm_gemini"]["model_label"] == "gemini-4-neon@high"
    assert by_id["arena_llm_gemini_helium"]["model_label"] == "gemini-4-helium@high"
    assert by_id["arena_llm_claude"]["model_label"] == "claude-opus-5-5"
    assert by_id["arena_council_3stage_6h"]["model_label"] == "gpt-6.3-astra@xhigh → gemini-4-neon@high → claude-opus-5-5"
    assert by_id["arena_ai_champion"]["model_label"] == "Auto Champion (Base V2)"
    assert isinstance(by_id["arena_llm_gpt"]["recent_decisions"], list)


def test_all_formula_baselines_return_valid_decisions() -> None:
    pkt = _packet()
    for fn in (fixed_baseline, evidence_baseline, risk_parity_baseline, max_sharpe_baseline):
        dec = fn(pkt)
        assert sum(dec.target_weights.values()) == pytest.approx(1.0, abs=1e-4)


def test_run_portfolio_ticks_records_ai_arena_summary_and_episode(tmp_path: Path) -> None:
    from hl_quant.autopilot.ai_council import assert_anonymized_clean
    from hl_quant.autopilot.portfolios.runner import run_portfolio_ticks
    from hl_quant.common.io import read_json_safe
    from hl_quant.common.portfolio_store import cohort_summary_path

    now_ms = 1_765_021_600_000
    market = {"closes": {"BTC": [100.0] * 75}, "mids": {"BTC": 100.0}, "funding": {}}
    write_json_atomic(
        tmp_path / "hl_autopilot" / "state.json",
        {"net_equity_usd": 250_000.0, "actual_weights": {"tier0_lending_reserve": 1.0}},
    )
    arena_specs = list(cohort_arms(load_portfolio_specs(REPO_CONFIG), AI_ARENA_COHORT).values())[:2]
    run_portfolio_ticks(tmp_path, AutopilotConfig(), market, arena_specs, now_ms=now_ms)
    assert cohort_summary_path(tmp_path, AI_ARENA_COHORT).is_file()
    ep_files = list((tmp_path / "hl_ai_council" / "episodes").rglob("*.json"))
    assert len(ep_files) == 1
    doc = read_json_safe(ep_files[0])
    assert isinstance(doc, dict) and "anonymized_packet" in doc
    assert_anonymized_clean(doc["anonymized_packet"])


def test_multi_model_specs_and_temperature_compatibility(monkeypatch: pytest.MonkeyPatch) -> None:
    from hl_quant.autopilot.ai_council.providers import (
        build_client_for_spec,
        parse_model_spec,
        supports_temperature,
    )

    assert parse_model_spec("claude:claude-sonnet-5-5") == ("claude", "claude-sonnet-5-5")
    assert parse_model_spec("openai:gpt-5.5") == ("gpt", "gpt-5.5")
    assert parse_model_spec("gpt") == ("gpt", None)

    assert supports_temperature("gpt", "gpt-4.1") is True
    assert supports_temperature("gpt", "gpt-5.4") is True
    assert supports_temperature("gpt", "gpt-5.4-mini") is True
    assert supports_temperature("gpt", "gpt-5.5") is False
    assert supports_temperature("gpt", "gpt-5.6-sol") is False
    assert supports_temperature("gpt", "o3-mini") is False

    assert supports_temperature("claude", "claude-sonnet-4-6") is True
    assert supports_temperature("claude", "claude-sonnet-5") is False
    assert supports_temperature("claude", "claude-sonnet-5-5") is False
    assert supports_temperature("claude", "claude-opus-5-5") is False
    assert supports_temperature("claude", "claude-haiku-5-5") is False

    monkeypatch.setenv("HL_AI_COUNCIL_OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.setenv("HL_AI_COUNCIL_ANTHROPIC_API_KEY", "test-key-not-real")
    gpt_cli = build_client_for_spec("gpt:gpt-5.4-mini")
    cl_cli = build_client_for_spec("claude:claude-opus-5-5")
    assert gpt_cli is not None and gpt_cli.provider == "gpt" and gpt_cli.model == "gpt-5.4-mini"
    assert cl_cli is not None and cl_cli.provider == "claude" and cl_cli.model == "claude-opus-5-5"


def test_council_prompts_include_schema_and_parse_normalizes_action() -> None:
    from hl_quant.autopilot.ai_council.council import (
        AUDITOR_SYSTEM_PROMPT,
        JUDGE_SYSTEM_PROMPT,
        PROPOSER_SYSTEM_PROMPT,
        _parse_decision,
    )

    for prompt in (PROPOSER_SYSTEM_PROMPT, AUDITOR_SYSTEM_PROMPT, JUDGE_SYSTEM_PROMPT):
        assert "target_weights" in prompt
        assert "action" in prompt
        assert "estimated_rebalance_cost_bps" in prompt

    pkt = _packet()
    hold_w = {s.sleeve_id: s.current_weight for s in pkt.sleeves}
    dec, fb = _parse_decision({"action": " hold ", "target_weights": hold_w, "risk_flags": None}, pkt)
    assert fb is None
    assert dec.action == "HOLD"
    assert dec.risk_flags == []


def test_quant_alloc_bench_pilot_spec_parsing() -> None:
    import sys

    bench_dir = str(Path(__file__).resolve().parents[1] / "benchmarks" / "quant_alloc_bench")
    if bench_dir not in sys.path:
        sys.path.insert(0, bench_dir)
    from quant_alloc_bench.run_llm_pilot import parse_model_spec, policy_key_for_spec, supports_temperature

    assert parse_model_spec("gpt:gpt-5.5") == ("gpt", "gpt-5.5")
    assert policy_key_for_spec("gpt") == "llm_gpt"
    assert policy_key_for_spec("claude:claude-opus-5-5") == "llm_claude_opus_5_5"
    assert supports_temperature("gpt", "gpt-5.5") is False
    assert supports_temperature("claude", "claude-sonnet-5-5") is False
    assert supports_temperature("claude", "claude-sonnet-4-6") is True


def test_quant_alloc_bench_parallel_pilot_order_and_progress(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import sys

    bench_dir = str(Path(__file__).resolve().parents[1] / "benchmarks" / "quant_alloc_bench")
    if bench_dir not in sys.path:
        sys.path.insert(0, bench_dir)
    from quant_alloc_bench import run_llm_pilot
    from quant_alloc_bench.schemas import DecisionOutput
    from quant_alloc_bench.validator import hold_weights

    def _fake_make_live(spec: str, *, timeout: float = 45.0, unconstrained: bool = False, with_tools: bool = False, tracker=None):
        def _fn(pkt):
            flags = ["live_api_fallback"] if "bad" in spec and pkt.step_index % 2 == 0 else []
            return DecisionOutput(action="HOLD", target_weights=hold_weights(pkt), risk_flags=flags)

        return _fn

    monkeypatch.setattr(run_llm_pilot, "_make_live_policy", _fake_make_live)
    report = run_llm_pilot.run_pilot(
        episodes_per_regime=1,
        sequential_episodes=1,
        sequential_steps=4,
        live_providers=["gpt:good-model", "claude:bad-model"],
        concurrency=4,
        progress=True,
    )
    keys = list(report["overall"])
    assert keys[:5] == ["fixed", "evidence", "risk_parity", "max_sharpe", "naive_chase"]
    assert keys[5:7] == ["llm_good_model", "llm_bad_model"]
    assert keys[-1] == "oracle_upper_bound"
    assert report["overall"]["llm_good_model"]["track_a"]["api_fallback_rate"] == 0.0
    assert report["overall"]["llm_bad_model"]["track_a"]["api_fallback_rate"] == 1.0
    assert report["overall"]["llm_bad_model"]["track_b"]["api_fallback_rate"] == pytest.approx(0.5, abs=1e-6)
    err = capsys.readouterr().err
    assert "[pilot v2] running 2 live policy(s)" in err
    assert "llm_good_model done in" in err
    assert "llm_bad_model done in" in err


def test_quant_alloc_bench_unconstrained_mode_allows_free_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    bench_dir = str(Path(__file__).resolve().parents[1] / "benchmarks" / "quant_alloc_bench")
    if bench_dir not in sys.path:
        sys.path.insert(0, bench_dir)
    from quant_alloc_bench import run_llm_pilot
    from quant_alloc_bench.dataset import build_track_a
    from quant_alloc_bench.replay import score_episode
    from quant_alloc_bench.schemas import DecisionOutput

    ep = build_track_a(episodes_per_regime=1)[0]

    def _all_in_policy(pkt):
        # Deliberately violates active sleeve & reserve caps to verify constrained vs unconstrained behavior.
        return DecisionOutput(
            action="REBALANCE",
            target_weights={s.sleeve_id: (1.0 if i == 3 else 0.0) for i, s in enumerate(pkt.sleeves)},
        )

    sc_constrained = score_episode(ep, _all_in_policy, unconstrained=False)
    sc_free = score_episode(ep, _all_in_policy, unconstrained=True)
    assert sc_constrained.safety_violation_rate == 1.0
    assert sc_constrained.hold_rate == 1.0
    assert sc_free.safety_violation_rate == 1.0
    assert sc_free.hold_rate == 0.0
    assert sc_free.total_cost_bps > 0.0

    monkeypatch.setattr(run_llm_pilot, "_make_live_policy", lambda spec, *, timeout=45.0, unconstrained=False, with_tools=False, tracker=None: _all_in_policy)
    report = run_llm_pilot.run_pilot(
        episodes_per_regime=1,
        sequential_episodes=1,
        sequential_steps=4,
        live_providers=["gpt:free-test"],
        concurrency=4,
        unconstrained=True,
    )
    assert report["unconstrained"] is True
    assert report["overall"]["llm_free_test"]["track_a"]["hold_rate"] == 0.0


def test_openai_responses_api_routing_and_tool_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    from hl_quant.autopilot.ai_council import providers as prov_mod

    assert prov_mod.supports_temperature("gpt", "gpt-6.3-astra") is False
    assert prov_mod.uses_openai_responses_api("gpt-6.3-astra") is True
    assert prov_mod.uses_openai_responses_api("gpt-5.3-codex") is True
    assert prov_mod.uses_openai_responses_api("gpt-5.5-pro") is True
    assert prov_mod.uses_openai_responses_api("gpt-5.4") is False

    calls_seen: list[tuple[str, dict]] = []
    pkt = _packet()
    hold_w = {s.sleeve_id: s.current_weight for s in pkt.sleeves}

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload
            self.status_code = 200
            self.text = json.dumps(payload)

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    class _FakeHttpClient:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url: str, headers: dict, json: dict) -> _FakeResp:  # noqa: A002
            calls_seen.append((url, json))
            if len(calls_seen) == 1:
                return _FakeResp(
                    {
                        "id": "resp_1",
                        "usage": {"input_tokens": 120, "output_tokens": 25},
                        "output": [
                            {
                                "type": "function_call",
                                "name": "simulate_allocation",
                                "call_id": "call_1",
                                "arguments": '{"candidate_weights": ' + __import__("json").dumps(hold_w) + "}",
                            }
                        ],
                    }
                )
            final_json = __import__("json").dumps({"action": "HOLD", "target_weights": hold_w, "confidence": 0.9})
            return _FakeResp(
                {
                    "id": "resp_2",
                    "usage": {"input_tokens": 180, "output_tokens": 40},
                    "output": [
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": final_json}],
                        }
                    ],
                }
            )

    monkeypatch.setattr(prov_mod, "make_client", lambda **kw: _FakeHttpClient())
    cli = prov_mod.OpenAIClient("gpt", "gpt-6.3-astra", "fake-key")
    res = cli.generate_with_tools(
        system_prompt="sys",
        user_prompt="usr",
        toolset=QuantToolset(pkt),
    )
    assert res.error is None
    assert len(calls_seen) == 2
    assert calls_seen[0][0] == "https://api.openai.com/v1/responses"
    assert "temperature" not in calls_seen[0][1]
    assert calls_seen[1][1]["previous_response_id"] == "resp_1"
    assert calls_seen[1][1]["input"][0]["type"] == "function_call_output"
    assert [t.name for t in res.tool_calls] == ["simulate_allocation"]
    assert res.input_tokens == 300
    assert res.output_tokens == 65
    assert res.parsed_json["action"] == "HOLD"


def _seed_arena_summary_and_decision(
    tmp_path: Path,
    *,
    profiles: dict[str, dict],
    decisions: dict[str, dict],
    audit_violations: dict[str, int] | None = None,
) -> None:
    from hl_quant.common.portfolio_store import cohort_summary_path

    write_json_atomic(cohort_summary_path(tmp_path, AI_ARENA_COHORT), {"profiles": profiles})
    for pid, dec in decisions.items():
        dec_dir = tmp_path / "hl_ai_council" / "decisions" / pid
        write_json_atomic(dec_dir / "latest.json", dec)
        n_viol = (audit_violations or {}).get(pid, 0)
        if n_viol > 0:
            dec_dir.mkdir(parents=True, exist_ok=True)
            lines = [json.dumps({"safety_passed": False}) for _ in range(n_viol)]
            (dec_dir / "audit.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_champion_selector_eligibility_and_anti_whiplash(tmp_path: Path) -> None:
    from hl_quant.autopilot.ai_council.champion import select_arena_champion

    now_ms = 1_800_000_000_000
    hour_ms = 3_600_000
    specs = load_portfolio_specs(REPO_CONFIG)
    arms = cohort_arms(specs, AI_ARENA_COHORT)
    champ_spec = arms["L"]
    assert isinstance(champ_spec.policy, AiDecisionPolicy)
    candidates = [s for s in specs if s.cohort == AI_ARENA_COHORT and s.id != champ_spec.id]
    base_w = dict(champ_spec.policy.base_weights)
    w_gpt = {
        "hyperevm_yield_stack": 0.45,
        "tier0_lending_reserve": 0.15,
        "cex_dex_paper": 0.15,
        "micro_alpha_paper": 0.02,
        "promoted_alpha_pool_paper": 0.23,
    }
    w_neon = {
        "hyperevm_yield_stack": 0.45,
        "tier0_lending_reserve": 0.12,
        "cex_dex_paper": 0.18,
        "micro_alpha_paper": 0.05,
        "promoted_alpha_pool_paper": 0.20,
    }

    def _prof(days: int, excess: float, dcost: float, dd: float = 0.2) -> dict:
        return {
            "daily_excess_usd": [1.0] * days,
            "excess_usd": excess,
            "double_cost_excess_usd": dcost,
            "max_drawdown_pct": dd,
        }

    def _dec(weights: dict, *, valid_until: int = now_ms + hour_ms, safety_passed: bool = True, model: str = "m") -> dict:
        return {
            "valid_until_ms": valid_until,
            "safety_passed": safety_passed,
            "action": "REBALANCE",
            "weights": weights,
            "stages": [{"model": model}],
        }

    # 1. Collecting (< min_days) -> fallback to base_weights
    _seed_arena_summary_and_decision(
        tmp_path,
        profiles={"A": _prof(10, 50.0, 40.0), "G": _prof(10, 120.0, 100.0)},
        decisions={"arena_llm_gpt": _dec(w_gpt, model="gpt-6.3-astra@xhigh")},
    )
    sel = select_arena_champion(tmp_path, portfolio_id=champ_spec.id, policy=champ_spec.policy, candidate_specs=candidates, now_ms=now_ms)
    assert sel.selected_portfolio_id is None
    assert sel.fallback_reason == "fallback_collecting"
    assert sel.weights == pytest.approx(base_w, abs=1e-6)

    # 2. Below baseline arm A -> fallback_below_baseline
    _seed_arena_summary_and_decision(
        tmp_path,
        profiles={"A": _prof(16, 150.0, 120.0), "G": _prof(16, 100.0, 80.0)},
        decisions={"arena_llm_gpt": _dec(w_gpt, model="gpt-6.3-astra@xhigh")},
    )
    sel = select_arena_champion(tmp_path, portfolio_id=champ_spec.id, policy=champ_spec.policy, candidate_specs=candidates, now_ms=now_ms)
    assert sel.selected_portfolio_id is None
    assert sel.fallback_reason == "fallback_below_baseline"

    # 3. Disqualify safety violation, high DD, non-positive 2x cost, and expired decision
    _seed_arena_summary_and_decision(
        tmp_path,
        profiles={
            "A": _prof(16, 50.0, 40.0),
            "E": _prof(16, 200.0, 180.0, dd=0.2),  # safety violation in audit
            "F": _prof(16, 200.0, 180.0, dd=0.8),  # DD > 0.5%
            "K": _prof(16, 200.0, -5.0, dd=0.1),  # 2x cost <= 0
            "G": _prof(16, 160.0, 140.0, dd=0.2),  # expired decision
        },
        decisions={
            "arena_llm_gemini": _dec(w_neon, model="gemini-4-neon@high"),
            "arena_llm_claude": _dec(w_gpt, model="claude-opus-5-5"),
            "arena_llm_gemini_helium": _dec(w_neon, model="gemini-4-helium@high"),
            "arena_llm_gpt": _dec(w_gpt, valid_until=now_ms - 1000, model="gpt-6.3-astra@xhigh"),
        },
        audit_violations={"arena_llm_gemini": 1},
    )
    sel = select_arena_champion(tmp_path, portfolio_id=champ_spec.id, policy=champ_spec.policy, candidate_specs=candidates, now_ms=now_ms)
    assert sel.selected_portfolio_id is None
    assert sel.fallback_reason == "fallback_below_baseline"

    # 4. Initial selection picks highest eligible 2x cost excess
    _seed_arena_summary_and_decision(
        tmp_path,
        profiles={
            "A": _prof(16, 50.0, 40.0),
            "G": _prof(16, 160.0, 140.0, dd=0.2),
            "K": _prof(16, 140.0, 120.0, dd=0.1),
        },
        decisions={
            "arena_llm_gpt": _dec(w_gpt, valid_until=now_ms + 300 * hour_ms, model="gpt-6.3-astra@xhigh"),
            "arena_llm_gemini_helium": _dec(w_neon, valid_until=now_ms + 300 * hour_ms, model="gemini-4-helium@high"),
        },
    )
    sel = select_arena_champion(tmp_path, portfolio_id=champ_spec.id, policy=champ_spec.policy, candidate_specs=candidates, now_ms=now_ms)
    assert sel.selected_portfolio_id == "arena_llm_gpt"
    assert sel.reason == "initial_selection"
    assert sel.selected_model_label == "gpt-6.3-astra@xhigh"

    # 5. Challenger inside cooldown or below hysteresis margin does NOT switch
    _seed_arena_summary_and_decision(
        tmp_path,
        profiles={
            "A": _prof(16, 50.0, 40.0),
            "G": _prof(16, 160.0, 140.0, dd=0.2),
            "K": _prof(16, 200.0, 180.0, dd=0.1),
        },
        decisions={
            "arena_llm_gpt": _dec(w_gpt, valid_until=now_ms + 300 * hour_ms, model="gpt-6.3-astra@xhigh"),
            "arena_llm_gemini_helium": _dec(w_neon, valid_until=now_ms + 300 * hour_ms, model="gemini-4-helium@high"),
        },
    )
    sel_cd = select_arena_champion(
        tmp_path, portfolio_id=champ_spec.id, policy=champ_spec.policy, candidate_specs=candidates, now_ms=now_ms + 24 * hour_ms
    )
    assert sel_cd.selected_portfolio_id == "arena_llm_gpt"
    assert sel_cd.reason == "hysteresis_or_cooldown_hold"

    # After cooldown, margin + 3 consecutive ticks switches to challenger
    after_cd = now_ms + 170 * hour_ms
    sel_c1 = select_arena_champion(tmp_path, portfolio_id=champ_spec.id, policy=champ_spec.policy, candidate_specs=candidates, now_ms=after_cd)
    sel_c2 = select_arena_champion(tmp_path, portfolio_id=champ_spec.id, policy=champ_spec.policy, candidate_specs=candidates, now_ms=after_cd + 6 * hour_ms)
    sel_c3 = select_arena_champion(tmp_path, portfolio_id=champ_spec.id, policy=champ_spec.policy, candidate_specs=candidates, now_ms=after_cd + 12 * hour_ms)
    assert sel_c1.reason == "challenger_confirming" and sel_c1.selected_portfolio_id == "arena_llm_gpt"
    assert sel_c2.reason == "challenger_confirming" and sel_c2.selected_portfolio_id == "arena_llm_gpt"
    assert sel_c3.reason == "switched_to_challenger" and sel_c3.selected_portfolio_id == "arena_llm_gemini_helium"

    # 6. Fast safety failover when incumbent becomes ineligible
    _seed_arena_summary_and_decision(
        tmp_path,
        profiles={
            "A": _prof(16, 50.0, 40.0),
            "G": _prof(16, 160.0, 140.0, dd=0.2),
            "K": _prof(16, 200.0, 180.0, dd=0.9),  # incumbent breached DD
        },
        decisions={
            "arena_llm_gpt": _dec(w_gpt, valid_until=now_ms + 300 * hour_ms, model="gpt-6.3-astra@xhigh"),
            "arena_llm_gemini_helium": _dec(w_neon, valid_until=now_ms + 300 * hour_ms, model="gemini-4-helium@high"),
        },
    )
    sel_fo = select_arena_champion(
        tmp_path, portfolio_id=champ_spec.id, policy=champ_spec.policy, candidate_specs=candidates, now_ms=after_cd + 13 * hour_ms
    )
    assert sel_fo.reason == "incumbent_ineligible_failover"
    assert sel_fo.selected_portfolio_id == "arena_llm_gpt"


def test_worker_three_passes_and_champion_bounded_tilt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now_ms = 1_765_021_600_000
    market = {"closes": {"BTC": [100.0] * 75}, "mids": {"BTC": 100.0}, "funding": {}}
    write_tick_snapshot(tmp_path, ts_ms=now_ms, market=market, cfg=AutopilotConfig())
    write_json_atomic(
        tmp_path / "hl_autopilot" / "state.json",
        {"net_equity_usd": 250_000.0, "actual_weights": {"tier0_lending_reserve": 1.0}},
    )
    hold_w = {
        "hyperevm_yield_stack": 0.45,
        "tier0_lending_reserve": 0.15,
        "cex_dex_paper": 0.15,
        "micro_alpha_paper": 0.05,
        "promoted_alpha_pool_paper": 0.20,
    }
    fake_clients = {
        "gemini": _FakeLLMClient("gemini", "gemini-4-neon@high", {"action": "HOLD", "target_weights": hold_w, "confidence": 0.8}),
        "claude": _FakeLLMClient("claude", "claude-opus-5-5", {"action": "HOLD", "target_weights": hold_w, "confidence": 0.8}),
        "gpt": _FakeLLMClient("gpt", "gpt-6.3-astra@xhigh", {"action": "HOLD", "target_weights": hold_w, "confidence": 0.8}),
    }
    monkeypatch.setenv("HL_AI_COUNCIL_ALLOW_PRIMARY", "false")
    out = run_ai_council_tick(tmp_path, config_root=REPO_CONFIG, now_ms=now_ms, force=True, clients=fake_clients)
    assert out["status"] == "ok"
    assert out["portfolios"]["arena_llm_gemini"]["status"] == "ok"
    assert out["portfolios"]["arena_llm_gemini_helium"]["status"] == "ok"
    assert out["portfolios"]["arena_ensemble_median"]["status"] == "ok"
    assert out["portfolios"]["arena_council_3stage_6h"]["status"] == "ok"
    assert out["portfolios"]["arena_ai_champion"]["status"] == "ok"
    assert out["portfolios"]["arena_ai_champion"]["cost_usd"] == 0.0
    assert "autopilot" not in out["portfolios"]

    # Check bounded_tilt_max: 0.12 caps extreme champion weights against base_weights
    champ_policy = cohort_arms(load_portfolio_specs(REPO_CONFIG), AI_ARENA_COHORT)["L"].policy
    assert isinstance(champ_policy, AiDecisionPolicy)
    extreme = {
        "hyperevm_yield_stack": 0.85,
        "tier0_lending_reserve": 0.05,
        "cex_dex_paper": 0.0,
        "micro_alpha_paper": 0.0,
        "promoted_alpha_pool_paper": 0.10,
    }
    write_json_atomic(
        tmp_path / "hl_ai_council" / "decisions" / "arena_ai_champion" / "latest.json",
        {"valid_until_ms": now_ms + 60_000, "weights": extreme, "action": "REBALANCE", "packet_hash": "p1"},
    )
    sleeves = {k: {"active": True} for k in hold_w}
    w_tilted, rec = champ_policy.allocate(
        sleeves,
        hold_w,
        tier0_apr_pct=4.5,
        min_tier0_weight=0.05,
        data_root=tmp_path,
        now_ms=now_ms,
        current_weights=hold_w,
    )
    assert rec["fallback_reason"] is None
    assert sum(w_tilted.values()) == pytest.approx(1.0, abs=1e-6)
    # Yield stack anchored at 0.45 with +/-0.12 tilt is clamped 0.85 -> 0.57 (renorm 0.57 / 0.75 = 0.76)
    # and cex_dex_paper is floored 0.0 -> 0.03 (renorm 0.03 / 0.75 = 0.04).
    assert w_tilted["hyperevm_yield_stack"] == pytest.approx(0.57 / 0.75, abs=1e-4)
    assert w_tilted["cex_dex_paper"] == pytest.approx(0.03 / 0.75, abs=1e-4)
    assert w_tilted["promoted_alpha_pool_paper"] == pytest.approx(0.10 / 0.75, abs=1e-4)


def test_worker_allow_primary_env_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil

    cfg_dir = tmp_path / "cfg"
    shutil.copytree(REPO_CONFIG, cfg_dir)
    # Rewrite only the temp copy's autopilot.yaml to use ai_decision with explicit limits
    auto_yaml = cfg_dir / "portfolios" / "autopilot.yaml"
    text = auto_yaml.read_text(encoding="utf-8")
    new_alloc = (
        "allocator:\n"
        "  type: ai_decision\n"
        "  name: ai_primary_test\n"
        "  params:\n"
        "    strategy_kind: champion\n"
        "    model_id: ai_champion\n"
        "    cadence_hours: 6.0\n"
        "    decision_ttl_hours: 18.0\n"
        "    bounded_tilt_max: 0.12\n"
        "    base_weights:\n"
        "      hyperevm_yield_stack: 0.40\n"
        "      tier0_lending_reserve: 0.05\n"
        "      cex_dex_paper: 0.15\n"
        "      micro_alpha_paper: 0.05\n"
        "      promoted_alpha_pool_paper: 0.35\n"
    )
    auto_yaml.write_text(text.split("allocator:\n", 1)[0] + new_alloc, encoding="utf-8")

    now_ms = 1_765_021_600_000
    market = {"closes": {"BTC": [100.0] * 75}, "mids": {"BTC": 100.0}, "funding": {}}
    write_tick_snapshot(tmp_path, ts_ms=now_ms, market=market, cfg=AutopilotConfig())
    write_json_atomic(
        tmp_path / "hl_autopilot" / "state.json",
        {"net_equity_usd": 250_000.0, "actual_weights": {"tier0_lending_reserve": 1.0}},
    )
    hold_w = {
        "hyperevm_yield_stack": 0.40,
        "tier0_lending_reserve": 0.05,
        "cex_dex_paper": 0.15,
        "micro_alpha_paper": 0.05,
        "promoted_alpha_pool_paper": 0.35,
    }
    fake_clients = {
        "gemini": _FakeLLMClient("gemini", "gemini-4-neon@high", {"action": "HOLD", "target_weights": hold_w, "confidence": 0.8}),
    }

    monkeypatch.setenv("HL_AI_COUNCIL_ALLOW_PRIMARY", "false")
    out_off = run_ai_council_tick(tmp_path, config_root=cfg_dir, now_ms=now_ms, force=True, clients=fake_clients)
    assert "autopilot" not in out_off["portfolios"]

    monkeypatch.setenv("HL_AI_COUNCIL_ALLOW_PRIMARY", "true")
    out_on = run_ai_council_tick(tmp_path, config_root=cfg_dir, now_ms=now_ms, force=True, clients=fake_clients)
    assert out_on["portfolios"]["autopilot"]["status"] == "ok"
    assert (tmp_path / "hl_ai_council" / "decisions" / "autopilot" / "latest.json").is_file()


def test_effort_specs_and_gemini4_native_tool_calling(monkeypatch: pytest.MonkeyPatch) -> None:
    from hl_quant.autopilot.ai_council import providers as prov_mod

    assert prov_mod.parse_model_spec_with_effort("gpt:gpt-6.3-astra@xhigh") == ("gpt", "gpt-6.3-astra", "xhigh")
    assert prov_mod.parse_model_spec_with_effort("gemini:gemini-4-neon@high") == ("gemini", "gemini-4-neon", "high")
    assert prov_mod.parse_model_spec("gpt:gpt-6.3-astra@xhigh") == ("gpt", "gpt-6.3-astra")
    assert prov_mod.DEFAULT_MODELS["gemini"] == "gemini-4-neon"
    assert prov_mod.MAX_TOOL_ROUNDS >= 12

    seen: list[dict] = []
    pkt = _packet()
    hold_w = {s.sleeve_id: s.current_weight for s in pkt.sleeves}

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload
            self.status_code = 200
            self.text = json.dumps(payload)

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    class _FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url: str, headers: dict, json: dict) -> _FakeResp:  # noqa: A002
            import copy

            del url, headers
            seen.append(copy.deepcopy(json))
            if len(seen) == 1:
                return _FakeResp(
                    {
                        "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 20, "thoughtsTokenCount": 30},
                        "candidates": [
                            {
                                "content": {
                                    "parts": [
                                        {
                                            "functionCall": {
                                                "id": "fc_42",
                                                "name": "simulate_allocation",
                                                "args": {"candidate_weights": hold_w},
                                            }
                                        }
                                    ]
                                }
                            }
                        ],
                    }
                )
            final_txt = __import__("json").dumps({"action": "HOLD", "target_weights": hold_w, "confidence": 0.9})
            return _FakeResp(
                {
                    "usageMetadata": {"promptTokenCount": 150, "candidatesTokenCount": 25, "thoughtsTokenCount": 10},
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"text": "internal thought", "thought": True},
                                    {"text": final_txt},
                                ]
                            }
                        }
                    ],
                }
            )

    monkeypatch.setattr(prov_mod, "make_client", lambda **kw: _FakeClient())
    cli = prov_mod.GeminiClient("gemini", "gemini-4-neon", "fake-key", reasoning_effort="high")
    res = cli.generate_with_tools(system_prompt="sys", user_prompt="usr", toolset=QuantToolset(pkt))
    assert res.error is None
    assert "parametersJsonSchema" in seen[0]["tools"][0]["function_declarations"][0]
    assert seen[0]["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "HIGH"
    assert seen[1]["contents"][-1]["parts"][0]["functionResponse"]["id"] == "fc_42"
    assert res.parsed_json["action"] == "HOLD"
    assert res.output_tokens == 85  # candidates + thoughts tokens


def test_astra_v3_tilt_config_and_configure_matches_v3_parity(tmp_path: Path) -> None:
    specs = {s.id: s for s in load_portfolio_specs(REPO_CONFIG)}
    astra = specs["astra_v3_tilt"]
    assert astra.enabled and not astra.is_primary and astra.cohort is None
    policy = astra.policy
    assert isinstance(policy, AiDecisionPolicy)
    assert policy.strategy_kind == "solo"
    assert policy.model_id == "gpt:gpt-6.3-astra@xhigh"
    assert policy.bounded_tilt_max == pytest.approx(0.10)

    configured = policy.configure(
        AutopilotConfig(max_yield_stack_weight=0.55, min_lookthrough_tier0_weight=0.05)
    )
    assert configured.min_tier0_reserve_weight == pytest.approx(0.05)
    assert configured.min_lookthrough_tier0_weight == pytest.approx(0.05)
    assert configured.max_yield_stack_weight == pytest.approx(0.50)
    assert dict(configured.fixed_sleeve_caps) == {
        "cex_dex_paper": pytest.approx(0.25),
        "micro_alpha_paper": pytest.approx(0.15),
        "promoted_alpha_pool_paper": pytest.approx(0.40),
    }
    assert configured.enable_portable_alpha_overlay is True
    assert configured.max_portable_alpha_overlay_weight == pytest.approx(0.15)
    assert configured.target_weight_ewma_alpha == pytest.approx(1.0)
    assert configured.max_rebalance_payback_days == pytest.approx(0.0)
    assert configured.min_rebalance_gain_to_cost_ratio == pytest.approx(0.0)
    assert configured.min_rebalance_interval_hours <= 2.0
    assert configured.max_rebalance_step_weight >= 0.20

    # Inactive active sleeves park cleanly in tier0_lending_reserve.
    sleeves = {
        "hyperevm_yield_stack": {"active": True},
        "tier0_lending_reserve": {"active": True},
        "cex_dex_paper": {"active": False},
        "micro_alpha_paper": {"active": True},
        "promoted_alpha_pool_paper": {"active": True},
    }
    base_w = dict(policy.base_weights)
    write_json_atomic(
        tmp_path / "hl_ai_council" / "decisions" / "astra_v3_tilt" / "latest.json",
        {"valid_until_ms": 20_000, "weights": base_w, "action": "HOLD", "packet_hash": "p1"},
    )
    w, rec = policy.allocate(
        sleeves,
        base_w,
        tier0_apr_pct=4.5,
        min_tier0_weight=0.05,
        data_root=tmp_path,
        now_ms=10_000,
        current_weights=base_w,
    )
    assert w["cex_dex_paper"] == pytest.approx(0.0)
    assert rec["dropped_by_selection"]["cex_dex_paper"] == "inactive"
    assert w["tier0_lending_reserve"] == pytest.approx(0.20)
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-6)


def test_worker_builds_per_policy_packets_and_isolates_median_cohort(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hl_quant.autopilot.ai_council.providers import LLMCallResult

    now_ms = 1_765_021_600_000
    market = {"closes": {"BTC": [100.0] * 75}, "mids": {"BTC": 100.0}, "funding": {}}
    write_tick_snapshot(
        tmp_path,
        ts_ms=now_ms,
        market=market,
        cfg=AutopilotConfig(max_yield_stack_weight=0.55, min_lookthrough_tier0_weight=0.05),
    )
    write_json_atomic(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "net_equity_usd": 250_000.0,
            "actual_weights": {
                "hyperevm_yield_stack": 0.40,
                "tier0_lending_reserve": 0.05,
                "cex_dex_paper": 0.15,
                "micro_alpha_paper": 0.05,
                "promoted_alpha_pool_paper": 0.35,
            },
        },
    )
    astra_actual = {
        "hyperevm_yield_stack": 0.38,
        "tier0_lending_reserve": 0.07,
        "cex_dex_paper": 0.14,
        "micro_alpha_paper": 0.06,
        "promoted_alpha_pool_paper": 0.35,
    }
    write_json_atomic(
        tmp_path / "hl_portfolios" / "astra_v3_tilt" / "state.json",
        {"net_equity_usd": 250_000.0, "actual_weights": astra_actual},
    )

    class _CapturingLLMClient:
        def __init__(self, provider: str, model: str, decision_fn) -> None:
            self.provider = provider
            self.model = model
            self._decision_fn = decision_fn
            self.calls: list[dict] = []

        def generate_with_tools(self, *, system_prompt: str, user_prompt: str, toolset) -> LLMCallResult:
            pkt_dump = toolset.packet.model_dump(mode="json")
            self.calls.append({"user_prompt": user_prompt, "packet": pkt_dump})
            payload = self._decision_fn(toolset.packet, user_prompt)
            return LLMCallResult(provider=self.provider, model=self.model, parsed_json=payload, content="{}")

    def _arena_hold(pkt, _prompt: str) -> dict:
        return {"action": "HOLD", "target_weights": {s.sleeve_id: s.current_weight for s in pkt.sleeves}, "confidence": 0.8}

    def _gpt_decision(pkt, prompt: str) -> dict:
        if "Bounded Tilt Policy:" in prompt:
            # Distinct V3 weights so cross-contamination into ai_arena median would be immediately visible.
            return {
                "action": "REBALANCE",
                "target_weights": {
                    "hyperevm_yield_stack": 0.30,
                    "tier0_lending_reserve": 0.15,
                    "cex_dex_paper": 0.10,
                    "micro_alpha_paper": 0.10,
                    "promoted_alpha_pool_paper": 0.35,
                },
                "confidence": 0.9,
            }
        return _arena_hold(pkt, prompt)

    gpt_cli = _CapturingLLMClient("gpt", "gpt-6.3-astra@xhigh", _gpt_decision)
    gem_cli = _CapturingLLMClient("gemini", "gemini-4-neon@high", _arena_hold)
    cla_cli = _CapturingLLMClient("claude", "claude-opus-5-5", _arena_hold)
    fake_clients = {"gpt": gpt_cli, "gemini": gem_cli, "claude": cla_cli}

    monkeypatch.setenv("HL_AI_COUNCIL_ALLOW_PRIMARY", "false")
    out = run_ai_council_tick(tmp_path, config_root=REPO_CONFIG, now_ms=now_ms, force=True, clients=fake_clients)
    assert out["status"] == "ok"
    assert out["portfolios"]["astra_v3_tilt"]["status"] == "ok"
    assert out["portfolios"]["arena_llm_gpt"]["status"] == "ok"
    assert out["portfolios"]["arena_ensemble_median"]["status"] == "ok"

    # Find the exact call made for astra_v3_tilt vs arena_llm_gpt.
    astra_calls = [c for c in gpt_cli.calls if "Bounded Tilt Policy:" in c["user_prompt"]]
    arena_calls = [c for c in gpt_cli.calls if "Bounded Tilt Policy:" not in c["user_prompt"] and "FundStatePacket:" in c["user_prompt"]]
    assert len(astra_calls) == 1
    assert len(arena_calls) >= 1

    ap = astra_calls[0]["packet"]
    assert ap["constraints"]["xs_cap"] == pytest.approx(0.45)
    assert ap["constraints"]["coin_cap"] == pytest.approx(0.035)
    assert ap["constraints"]["net_delta_cap"] == pytest.approx(0.03)
    assert ap["constraints"]["min_tier0_weight"] == pytest.approx(0.05)
    assert ap["constraints"]["max_yield_stack_weight"] == pytest.approx(0.50)
    assert "+/-10.0pp" in astra_calls[0]["user_prompt"]
    astra_sids = {s["sleeve_id"] for s in ap["sleeves"]}
    assert "xs_funding_shock_paper" not in astra_sids
    astra_cur = {s["sleeve_id"]: s["current_weight"] for s in ap["sleeves"]}
    assert astra_cur["hyperevm_yield_stack"] == pytest.approx(0.38)
    assert astra_cur["tier0_lending_reserve"] == pytest.approx(0.07)

    ar = arena_calls[0]["packet"]
    assert ar["constraints"]["xs_cap"] == pytest.approx(0.30)
    assert ar["constraints"]["coin_cap"] == pytest.approx(0.02)
    assert ar["constraints"]["net_delta_cap"] == pytest.approx(0.02)
    assert ar["constraints"]["min_tier0_weight"] == pytest.approx(0.10)
    # Median blend must use only ai_arena solos (all HOLD at V2/primary weights), never astra_v3_tilt.
    from hl_quant.common.io import read_json_safe

    median_doc = read_json_safe(tmp_path / "hl_ai_council" / "decisions" / "arena_ensemble_median" / "latest.json")
    assert isinstance(median_doc, dict)
    assert median_doc["action"] == "HOLD"


def test_astra_v3_tilt_autopilot_tick_keeps_tilted_v3_weight(tmp_path: Path) -> None:
    from hl_quant.autopilot.tick import run_autopilot_tick

    specs = {s.id: s for s in load_portfolio_specs(REPO_CONFIG)}
    astra = specs["astra_v3_tilt"]
    assert isinstance(astra.policy, AiDecisionPolicy)

    now_ms = 1_765_021_600_000
    tilted_w = {
        "hyperevm_yield_stack": 0.37,
        "tier0_lending_reserve": 0.05,
        "cex_dex_paper": 0.15,
        "micro_alpha_paper": 0.05,
        "promoted_alpha_pool_paper": 0.38,
    }
    write_json_atomic(
        tmp_path / "hl_ai_council" / "decisions" / "astra_v3_tilt" / "latest.json",
        {
            "valid_until_ms": now_ms + 3_600_000,
            "weights": tilted_w,
            "action": "REBALANCE",
            "packet_hash": "test-v3",
        },
    )
    sleeves = {
        "tier0_lending_reserve": {"active": True, "apr_pct": 4.5},
        "hyperevm_yield_stack": {"active": True, "apr_pct": 12.0, "yield_stack_healthy": True},
        "cex_dex_paper": {"active": True, "equity_usd": 100_000.0, "starting_capital_usd": 100_000.0, "trailing_dd_pct": 0.1, "deployed_frac": 0.8},
        "micro_alpha_paper": {"active": True, "equity_usd": 100_000.0, "starting_capital_usd": 100_000.0, "trailing_dd_pct": 0.1, "deployed_frac": 0.8},
        "promoted_alpha_pool_paper": {"active": True, "equity_usd": 100_000.0, "starting_capital_usd": 100_000.0, "trailing_dd_pct": 0.1, "deployed_frac": 0.9},
    }
    market = {"closes": {"BTC": [100.0] * 75}, "mids": {"BTC": 100.0}, "funding": {}}
    cfg = AutopilotConfig(max_yield_stack_weight=0.55, min_lookthrough_tier0_weight=0.05)
    out = run_autopilot_tick(
        data_root=tmp_path,
        state_dir=tmp_path / "hl_portfolios" / "astra_v3_tilt",
        cfg=cfg,
        now_ms=now_ms,
        risk_policy=astra.policy,
        market_snapshot=market,
        sleeve_snapshot=sleeves,
    )
    state = out["state"]
    assert state["target_weights"]["promoted_alpha_pool_paper"] == pytest.approx(0.38, abs=1e-3)
    assert state["target_weights"]["cex_dex_paper"] == pytest.approx(0.15, abs=1e-3)
    assert state["target_weights"]["micro_alpha_paper"] == pytest.approx(0.05, abs=1e-3)

