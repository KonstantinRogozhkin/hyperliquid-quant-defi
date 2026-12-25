"""Regression tests for AI Arena P0/P1 fixes and zero-cost Gemini CLI OAuth client."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
from typing import Any

import pytest
import yaml

from hl_quant.autopilot.ai_council import champion, council, gemini_cli, packet, providers, worker
from hl_quant.autopilot.ai_council.providers import LLMCallResult
from hl_quant.autopilot.ai_council.tools import QuantToolset
from hl_quant.autopilot.ai_council.validator import hold_weights
from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.portfolios.allocators import AiDecisionPolicy
from hl_quant.autopilot.portfolios.spec import load_portfolio_specs

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_CONFIG = REPO_ROOT / "config"


def _synthetic_btc_closes(days: int = 30, daily_vol_pct: float = 2.0) -> list[float]:
    px = 90_000.0
    out = [px]
    step = daily_vol_pct / 100.0
    for i in range(days):
        px *= math.exp(step if i % 2 == 0 else -step)
        out.append(px)
    return out


def _sample_packet() -> packet.FundStatePacket:
    sleeves = {
        "hyperevm_yield_stack": {"active": True},
        "tier0_lending_reserve": {"active": True, "apr_pct": 7.06},
        "cex_dex_paper": {"active": True, "expected_net_apr_pct": 11.1, "deployed_frac": 0.9},
        "micro_alpha_paper": {"active": True, "expected_net_apr_pct": 10.9, "deployed_frac": 0.5},
        "promoted_alpha_pool_paper": {
            "active": True,
            "equity_usd": 49_700.0,
            "starting_capital_usd": 50_000.0,
            "active_models": 48,
            "pool_tick_metrics": {"integrity_ok": True, "active_models": 48, "live_hours": 120.0},
        },
    }
    state = {
        "net_equity_usd": 250_000.0,
        "yield_stack_apr_pct": 17.05,
        "actual_weights": {
            "hyperevm_yield_stack": 0.45,
            "tier0_lending_reserve": 0.15,
            "cex_dex_paper": 0.15,
            "micro_alpha_paper": 0.05,
            "promoted_alpha_pool_paper": 0.20,
        },
    }
    return packet.build_fund_state_packet(
        sleeves=sleeves,
        state=state,
        cfg=AutopilotConfig(max_yield_stack_weight=0.55),
        ts_ms=1_800_000_000_000,
        btc_dvol=30.0,
        daily_closes={"BTC": _synthetic_btc_closes()},
    )


def test_packet_exposes_yield_stack_apr_graduation_stage_and_dvol_vrp() -> None:
    pkt = _sample_packet()
    by_id = {s.sleeve_id: s for s in pkt.sleeves}
    assert by_id["hyperevm_yield_stack"].expected_apr_pct == pytest.approx(17.05)
    assert by_id["tier0_lending_reserve"].expected_apr_pct == pytest.approx(7.06)
    assert by_id["promoted_alpha_pool_paper"].graduation_stage == "shadow"
    assert pkt.cross_structure.btc_dvol_vrp_pct is not None
    assert pkt.cross_structure.btc_dvol_vrp_pct < 0.0


def test_packet_yield_stack_apr_falls_back_to_blended_rates() -> None:
    sleeves = {
        "hyperevm_yield_stack": {"active": True},
        "tier0_lending_reserve": {
            "active": True,
            "apr_pct": 7.0,
            "yield_stack_apr_pct": 16.0,
            "yield_stack_protocol_aprs": {"kinetiq_vk": 18.0, "felix_feusd": 14.0},
            "yield_stack_issuer_shares": {"kinetiq": 0.5, "felix": 0.5},
        },
    }
    pkt = packet.build_fund_state_packet(
        sleeves=sleeves,
        state={"net_equity_usd": 250_000.0, "actual_weights": {"hyperevm_yield_stack": 0.45, "tier0_lending_reserve": 0.55}},
        cfg=AutopilotConfig(max_yield_stack_weight=0.55),
        ts_ms=1_800_000_000_000,
    )
    by_id = {s.sleeve_id: s for s in pkt.sleeves}
    assert by_id["hyperevm_yield_stack"].expected_apr_pct > 0.0
    assert pkt.cross_structure.yield_stack_rates == {"kinetiq_vk": 18.0, "felix_feusd": 14.0}
    assert pkt.cross_structure.yield_stack_issuers == {"kinetiq": 0.5, "felix": 0.5}


def test_gemini_cli_env_scrubbing_and_model_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "secret-gem")
    monkeypatch.setenv("GOOGLE_API_KEY", "secret-goog")
    monkeypatch.setenv("HL_TESTNET_PRIVATE_KEY", "0xdeadbeef")
    monkeypatch.setenv("HL_AI_COUNCIL_GEMINI_API_KEY", "secret-council")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "bot123:abc")
    monkeypatch.setenv("SOME_NEW_WORKER_VAR", "secret-nobody-listed")
    monkeypatch.setenv("LC_ALL", "C.UTF-8")

    clean = gemini_cli.build_scrubbed_gemini_cli_env()
    for leaked in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "HL_TESTNET_PRIVATE_KEY",
        "HL_AI_COUNCIL_GEMINI_API_KEY",
        "TELEGRAM_BOT_TOKEN",
        "SOME_NEW_WORKER_VAR",
    ):
        assert leaked not in clean
    assert clean["NO_BROWSER"] == "true"
    assert clean["PATH"] and clean["LC_ALL"] == "C.UTF-8"

    assert gemini_cli.normalize_agy_model("gemini-4-helium", "high") == ("gemini-helium-high", "high")
    assert gemini_cli.normalize_agy_model("gemini-4-neon", None) == ("gemini-4-neon-high", "high")
    assert gemini_cli.normalize_agy_model("custom-model", "low") == ("custom-model", "low")

    calls: list[list[str]] = []
    pkt = _sample_packet()
    hold_w = hold_weights(pkt)

    def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(argv))
        assert kwargs["shell"] is False
        assert kwargs["env"]["NO_BROWSER"] == "true"
        assert "GEMINI_API_KEY" not in kwargs["env"]
        assert "--output-format" in argv and "json" in argv
        assert "--disable-slash-commands" in argv
        assert "--print-timeout" in argv
        assert "-p" in argv
        if "--model" in argv:
            return subprocess.CompletedProcess(argv, 1, "", "Model not found: gemini-4-neon-high")
        payload = {
            "status": "SUCCESS",
            "response": json.dumps(
                {
                    "action": "HOLD",
                    "target_weights": hold_w,
                    "confidence": 0.8,
                    "rationale_summary": "All constraints healthy.",
                    "risk_flags": [],
                }
            ),
            "usage": {"input_tokens": 120, "output_tokens": 45, "thinking_tokens": 15},
        }
        return subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")

    monkeypatch.setattr(gemini_cli.subprocess, "run", fake_run)
    cli = gemini_cli.GeminiCliClient("gemini-4-neon", cli_bin="/usr/local/bin/agy", reasoning_effort="high")
    res = cli.generate_with_tools(
        system_prompt="sys",
        user_prompt="usr",
        toolset=QuantToolset(pkt),
    )
    assert len(calls) == 2
    assert "--model" in calls[0] and "gemini-4-neon-high" in calls[0]
    assert "--effort" in calls[0] and "high" in calls[0]
    assert "--model" not in calls[1]
    assert res.error is None
    assert res.estimated_cost_usd == 0.0
    assert res.input_tokens == 120
    assert res.output_tokens == 60
    assert res.parsed_json["action"] == "HOLD"
    assert len(res.tool_calls) == 4

    def fake_error_status(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        del kwargs
        return subprocess.CompletedProcess(
            argv,
            0,
            json.dumps({"status": "ERROR", "error": "quota exhausted"}),
            "",
        )

    monkeypatch.setattr(gemini_cli.subprocess, "run", fake_error_status)
    err_res = cli.generate_with_tools(
        system_prompt="sys",
        user_prompt="usr",
        toolset=QuantToolset(pkt),
    )
    assert err_res.error == "GeminiCliError:status_ERROR"
    assert err_res.estimated_cost_usd == 0.0


def test_gemini_backend_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_CLI_HOME", str(tmp_path))
    monkeypatch.setenv("HL_AI_COUNCIL_GEMINI_API_KEY", "dummy-api-key")
    monkeypatch.setattr(gemini_cli, "resolve_gemini_cli_bin", lambda: "/usr/local/bin/agy")

    # auto without creds -> HTTP API client
    monkeypatch.setenv("HL_AI_COUNCIL_GEMINI_BACKEND", "auto")
    auto_no_creds = providers.build_client_for_spec("gemini:gemini-4-neon")
    assert isinstance(auto_no_creds, providers.GeminiClient)

    # stale legacy oauth_creds.json must NOT activate agy CLI
    creds_dir = tmp_path / ".gemini"
    creds_dir.mkdir()
    (creds_dir / "oauth_creds.json").write_text('{"access_token":"old","refresh_token":"old"}', encoding="utf-8")
    auto_legacy_only = providers.build_client_for_spec("gemini:gemini-4-neon")
    assert isinstance(auto_legacy_only, providers.GeminiClient)

    # agy v1.6.1 unified token file detected in 0ms without spawning subprocess
    def _fail_run(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("subprocess must not be called when unified token file exists")

    monkeypatch.setattr(gemini_cli.subprocess, "run", _fail_run)
    agy_dir = creds_dir / "antigravity-cli"
    agy_dir.mkdir()
    (agy_dir / "antigravity-oauth-token-unified").write_text('{"access_token":"unified","refresh_token":"ref"}', encoding="utf-8")
    assert gemini_cli.has_gemini_cli_oauth_creds() is True
    auto_with_unified = providers.build_client_for_spec("gemini:gemini-4-neon")
    assert isinstance(auto_with_unified, gemini_cli.GeminiCliClient)

    # auto with jetski-standalone-oauth-token -> GeminiCliClient
    (agy_dir / "antigravity-oauth-token-unified").unlink()
    (creds_dir / "jetski-standalone-oauth-token").write_text('{"access_token":"tok","refresh_token":"ref"}', encoding="utf-8")
    auto_with_creds = providers.build_client_for_spec("gemini:gemini-4-neon")
    assert isinstance(auto_with_creds, gemini_cli.GeminiCliClient)

    # api explicitly forces HTTP client even with oauth token
    monkeypatch.setenv("HL_AI_COUNCIL_GEMINI_BACKEND", "api")
    api_forced = providers.build_client_for_spec("gemini:gemini-4-neon")
    assert isinstance(api_forced, providers.GeminiClient)

    # cli explicitly forces CLI client
    monkeypatch.setenv("HL_AI_COUNCIL_GEMINI_BACKEND", "cli")
    cli_forced = providers.build_client_for_spec("gemini:gemini-4-neon")
    assert isinstance(cli_forced, gemini_cli.GeminiCliClient)


class _SeqClient:
    def __init__(self, provider: str, model: str, results: list[LLMCallResult]) -> None:
        self.provider = provider
        self.model = model
        self._results = list(results)
        self.calls = 0

    def generate_with_tools(self, *, system_prompt: str, user_prompt: str, toolset: QuantToolset, max_rounds: int = 12) -> LLMCallResult:
        del system_prompt, user_prompt, toolset, max_rounds
        self.calls += 1
        return self._results.pop(0) if len(self._results) > 1 else self._results[0]


def test_council_self_repair_stage1_reuse_and_provider_fallback() -> None:
    pkt = _sample_packet()
    hold_w = hold_weights(pkt)
    bad_step_w = dict(hold_w)
    bad_step_w["hyperevm_yield_stack"] = 0.20
    bad_step_w["tier0_lending_reserve"] = 0.40  # 25pp step > 15pp limit
    good_w = dict(hold_w)
    good_w["hyperevm_yield_stack"] = 0.40
    good_w["tier0_lending_reserve"] = 0.20

    repair_cli = _SeqClient(
        "gpt",
        "gpt-test",
        [
            LLMCallResult(provider="gpt", model="gpt-test", content="", parsed_json={"action": "REBALANCE", "target_weights": bad_step_w, "confidence": 0.7}),
            LLMCallResult(provider="gpt", model="gpt-test", content="", parsed_json={"action": "REBALANCE", "target_weights": good_w, "confidence": 0.75}),
        ],
    )
    solo = council.run_solo(pkt, repair_cli, role_name="gpt")
    assert repair_cli.calls == 2
    assert solo.safety_passed is True
    assert solo.fallback_reason is None
    assert "self_repaired" in solo.final_decision.risk_flags

    # Stage 1 cached proposal reuse + fallback client when auditor returns 402
    proposer = _SeqClient("gpt", "gpt-test", [])
    bad_auditor = _SeqClient("gemini", "gemini-test", [LLMCallResult(provider="gemini", model="gemini-test", content="", error="HTTPStatusError:402:RESOURCE_EXHAUSTED")])
    backup = _SeqClient("claude", "claude-test", [LLMCallResult(provider="claude", model="claude-test", content="", parsed_json={"action": "HOLD", "target_weights": hold_w, "confidence": 0.8})])
    judge = _SeqClient("claude", "claude-test", [LLMCallResult(provider="claude", model="claude-test", content="", parsed_json={"action": "HOLD", "target_weights": hold_w, "confidence": 0.9})])

    res = council.run_three_stage_council(
        pkt,
        proposer,
        bad_auditor,
        judge,
        cached_proposal=solo.stages[0],
        fallback_clients=[bad_auditor, backup],
    )
    assert proposer.calls == 0
    assert res.stages[0].estimated_cost_usd == 0.0
    assert res.stages[1].provider == "claude"
    assert res.safety_passed is True


def test_champion_ignores_soft_step_violation_but_blocks_critical_violation(tmp_path: Path) -> None:
    audit_soft = tmp_path / "hl_ai_council" / "decisions" / "soft_arm" / "audit.jsonl"
    audit_soft.parent.mkdir(parents=True)
    audit_soft.write_text(
        json.dumps({"safety_passed": False, "fallback_reason": "safety_violation:step_limit_exceeded:tier0:0.20>0.15"}) + "\n",
        encoding="utf-8",
    )
    assert champion._count_safety_violations(tmp_path, "soft_arm") == 0

    audit_crit = tmp_path / "hl_ai_council" / "decisions" / "crit_arm" / "audit.jsonl"
    audit_crit.parent.mkdir(parents=True)
    audit_crit.write_text(
        json.dumps({"safety_passed": False, "fallback_reason": "safety_violation:quarantined_sleeve_nonzero:stat_arb:0.10"}) + "\n",
        encoding="utf-8",
    )
    assert champion._count_safety_violations(tmp_path, "crit_arm") == 1


def test_worker_event_driven_calm_gate() -> None:
    pkt = _sample_packet()
    now_ms = 1_800_000_000_000
    prev = {
        "safety_passed": True,
        "fallback_reason": None,
        "generated_at_ms": now_ms - 6 * 3_600_000,
        "packet_summary": worker._packet_summary(pkt),
    }
    # Negative btc_dvol_vrp_pct must NOT skip
    assert worker._should_skip_calm_tick(prev, pkt, now_ms=now_ms) is False

    calm_pkt = pkt.model_copy(
        update={
            "cross_structure": pkt.cross_structure.model_copy(update={"btc_dvol_vrp_pct": 5.0}),
        }
    )
    prev["packet_summary"] = worker._packet_summary(calm_pkt)
    assert worker._should_skip_calm_tick(prev, calm_pkt, now_ms=now_ms) is True
    # Older than 24h forces refresh
    prev_old = {**prev, "generated_at_ms": now_ms - 25 * 3_600_000}
    assert worker._should_skip_calm_tick(prev_old, calm_pkt, now_ms=now_ms) is False


def test_docker_gemini_cli_privilege_isolation() -> None:
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.dokploy.yml").read_text(encoding="utf-8"))
    worker_svc = compose["services"]["worker"]
    backend_svc = compose["services"]["backend"]
    market_svc = compose["services"]["market-data"]

    assert "hl-gemini-auth:/home/appuser/.gemini:rw" in worker_svc["volumes"]
    assert "HL_AI_COUNCIL_GEMINI_BACKEND" in worker_svc["environment"]
    assert "HL_AI_COUNCIL_EVENT_DRIVEN" in worker_svc["environment"]
    assert not any("hl-gemini-auth" in str(v) for v in backend_svc.get("volumes", []))
    assert not any("hl-gemini-auth" in str(v) for v in market_svc.get("volumes", []))
    assert "hl-gemini-auth" in compose["volumes"]

    df_text = (REPO_ROOT / "docker" / "backend.Dockerfile").read_text(encoding="utf-8")
    backend_stage = df_text.partition("FROM base AS backend")[2].partition("FROM base AS worker")[0]
    worker_stage = df_text.partition("FROM base AS worker")[2]
    assert "agy-cli" not in backend_stage
    assert "node:22" not in df_text
    assert "COPY --from=agy-cli" in worker_stage
    assert "USER appuser" in worker_stage


def test_worker_closes_key_and_median_hydrates_cached_solos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now_ms = 1_800_000_000_000
    snap_market = {"closes": {"BTC": _synthetic_btc_closes()}, "btc_dvol": 30.0}
    monkeypatch.setattr(worker, "read_tick_snapshot", lambda *_a, **_kw: (now_ms, snap_market, AutopilotConfig(max_yield_stack_weight=0.55)))
    monkeypatch.setattr(
        worker,
        "_read_tick_sleeves",
        lambda *_a, **_kw: {
            "hyperevm_yield_stack": {"active": True},
            "tier0_lending_reserve": {"active": True, "apr_pct": 7.0},
            "cex_dex_paper": {"active": True, "expected_net_apr_pct": 11.0, "deployed_frac": 0.9},
            "micro_alpha_paper": {"active": True, "expected_net_apr_pct": 10.0, "deployed_frac": 0.5},
            "promoted_alpha_pool_paper": {"active": True, "equity_usd": 50_000.0, "starting_capital_usd": 50_000.0},
        },
    )
    valid_w = {
        "hyperevm_yield_stack": 0.45,
        "tier0_lending_reserve": 0.15,
        "cex_dex_paper": 0.15,
        "micro_alpha_paper": 0.05,
        "promoted_alpha_pool_paper": 0.20,
    }
    for solo_id in ("arena_llm_claude", "arena_llm_gpt"):
        p = worker._decision_path(tmp_path, solo_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(
                {
                    "version": 1,
                    "portfolio_id": solo_id,
                    "generated_at_ms": now_ms - 1_000,  # not_due
                    "valid_until_ms": now_ms + 3_600_000,
                    "packet_hash": "abc",
                    "action": "HOLD",
                    "weights": valid_w,
                    "decision": {"confidence": 0.8},
                    "safety_passed": True,
                    "fallback_reason": None,
                }
            ),
            encoding="utf-8",
        )
    for other_id in ("arena_llm_gemini", "arena_llm_gemini_helium", "arena_council_3stage_6h", "arena_council_3stage_12h"):
        p = worker._decision_path(tmp_path, other_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"generated_at_ms": now_ms - 1_000, "valid_until_ms": now_ms + 3_600_000}), encoding="utf-8")
    # Use a client that fails if invoked so we prove Median Blend hydrated from disk with 0 LLM calls.
    no_call = _SeqClient("claude", "claude-test", [])

    def _boom(**_kw: Any) -> LLMCallResult:
        raise AssertionError("Median blend must hydrate fresh solo decisions from disk without calling LLM")

    no_call.generate_with_tools = _boom  # type: ignore[method-assign]
    monkeypatch.setenv("HL_AI_COUNCIL_EVENT_DRIVEN", "false")
    worker.run_ai_council_tick(tmp_path, config_root=REPO_CONFIG, now_ms=now_ms, force=False, clients={"claude": no_call})
    median_doc = json.loads(worker._decision_path(tmp_path, "arena_ensemble_median").read_text(encoding="utf-8"))
    assert median_doc["fallback_reason"] is None
    assert median_doc["safety_passed"] is True

    # Verify episode snapshot captured BTC DVOL-VRP from market["closes"]
    ep_files = list((tmp_path / "hl_ai_council" / "episodes").rglob("*.json*"))
    assert ep_files
    ep_doc = json.loads(ep_files[0].read_text(encoding="utf-8"))
    assert ep_doc["packet"]["cross_structure"]["btc_dvol_vrp_pct"] < 0.0


def test_portfolio_compare_marks_disabled_metamodel_paused(tmp_path: Path) -> None:
    from hl_quant import hl_portfolio_compare as pc

    (tmp_path / "hl_worker_status.json").write_text(
        json.dumps({"jobs": [{"name": "metamodel_paper", "enabled": False, "state": "disabled"}]}),
        encoding="utf-8",
    )
    payload = pc.build_portfolio_compare_payload(
        tmp_path,
        analytics={"leaderboard": [{"id": "metamodel", "name": "MetaModel", "equity_usd": 99_500.0}], "curves": {}},
        now_ms=1_800_000_000_000,
        portfolio_specs=[],
    )
    mm = next(p for p in payload["portfolios"] if p["id"] == "metamodel")
    assert mm["status"] == "paused"


def test_anonymize_preserves_dvol_vrp_and_corr_matrix_avoids_shrinkage_collapse() -> None:
    import numpy as np

    pkt = _sample_packet()
    assert pkt.cross_structure.btc_dvol_vrp_pct is not None
    anon, _ = packet.anonymize_packet(pkt)
    assert anon.cross_structure.btc_dvol_vrp_pct == pytest.approx(pkt.cross_structure.btc_dvol_vrp_pct)
    packet.assert_anonymized_clean(anon)

    # Low-vol sleeve (0.5% ann) vs high-vol sleeve (30% ann) with real negative correlation
    rng = np.arange(16, dtype=float)
    base = np.sin(rng * 0.9)
    tracks = {
        "low_vol": base * 0.00025,
        "high_vol": -base * 0.015,
        "constant": np.zeros(16, dtype=float),
    }
    corr, n_eff = packet._corr_matrix(tracks, 30)
    assert corr["low_vol"]["high_vol"] < -0.4
    assert corr["low_vol"]["high_vol"] == pytest.approx(corr["high_vol"]["low_vol"])
    assert corr["low_vol"]["constant"] == 0.0
    assert corr["constant"]["constant"] == 1.0
    assert 1.0 <= n_eff <= 3.0


def test_simulate_allocation_reports_30d_yield_stack_payback() -> None:
    pkt = _sample_packet()
    toolset = QuantToolset(pkt)
    cur = hold_weights(pkt)
    cand = dict(cur)
    cand["hyperevm_yield_stack"] = cur["hyperevm_yield_stack"] + 0.10
    cand["tier0_lending_reserve"] = cur["tier0_lending_reserve"] - 0.10
    sim = toolset.simulate_allocation(cand)
    assert "gross_gain_bps_30d" in sim
    assert "expected_net_gain_bps_30d" in sim
    assert "double_cost_net_gain_bps_30d" in sim
    assert sim["gross_gain_bps_30d"] > sim["gross_gain_bps_7d"]
    assert sim["expected_net_gain_bps_30d"] > 0.0
    assert sim["payback_days"] is not None and sim["payback_days"] < 14.0


def test_three_stage_council_asymmetry_gate_allows_core_yield_stack_and_blocks_tactical_or_piggyback() -> None:
    class _StaticLLM:
        def __init__(self, weights: dict[str, float]) -> None:
            self.provider = "mock"
            self.model = "mock-1"
            self._weights = weights

        def generate_with_tools(
            self,
            *,
            system_prompt: str,
            user_prompt: str,
            toolset: QuantToolset,
            max_rounds: int = 4,
        ) -> LLMCallResult:
            dec = {
                "action": "REBALANCE",
                "target_weights": self._weights,
                "expected_net_gain_bps_7d": 10.0,
                "estimated_rebalance_cost_bps": 1.0,
                "confidence": 0.8,
                "rationale_summary": "test allocation",
                "risk_flags": [],
            }
            return LLMCallResult(
                provider=self.provider,
                model=self.model,
                content=json.dumps(dec),
                parsed_json=dec,
            )

    def _make_pkt(*, ys_apr: float, ys_cost_bps: float = 15.0) -> packet.FundStatePacket:
        sleeves = {
            "hyperevm_yield_stack": {"active": True},
            "tier0_lending_reserve": {"active": True, "apr_pct": 5.0},
            "cex_dex_paper": {"active": True, "expected_net_apr_pct": 8.0, "deployed_frac": 0.9},
            "micro_alpha_paper": {"active": True, "expected_net_apr_pct": 6.0, "deployed_frac": 0.9},
        }
        state = {
            "net_equity_usd": 250_000.0,
            "yield_stack_apr_pct": ys_apr,
            "actual_weights": {
                "hyperevm_yield_stack": 0.25,
                "tier0_lending_reserve": 0.55,
                "cex_dex_paper": 0.10,
                "micro_alpha_paper": 0.10,
            },
        }
        pkt = packet.build_fund_state_packet(
            sleeves=sleeves,
            state=state,
            cfg=AutopilotConfig(max_yield_stack_weight=0.55),
            ts_ms=1_800_000_000_000,
            btc_dvol=30.0,
            daily_closes={"BTC": _synthetic_btc_closes()},
        )
        new_sleeves = [
            s.model_copy(update={"rebalance_cost_bps_oneway": ys_cost_bps})
            if s.sleeve_id == "hyperevm_yield_stack"
            else (
                s.model_copy(update={"rebalance_cost_bps_oneway": 10.0})
                if s.sleeve_id == "cex_dex_paper"
                else s
            )
            for s in pkt.sleeves
        ]
        new_constraints = pkt.constraints.model_copy(update={"max_step_change": 0.25})
        return pkt.model_copy(update={"sleeves": new_sleeves, "constraints": new_constraints})

    # 1) Core hyperevm_yield_stack entry: +10% shift from tier0 (5% APR) into YS (20% APR) at 15 bps one-way cost
    #    gross_7d ~ 2.88 bps < 2.5 * 1.5 = 3.75 bps, but net_30d ~ 10.83 bps >= 3.75 bps and payback ~ 3.65d <= 14d -> ALLOW
    pkt_ok = _make_pkt(ys_apr=20.0, ys_cost_bps=15.0)
    w_ok = {
        "hyperevm_yield_stack": 0.35,
        "tier0_lending_reserve": 0.45,
        "cex_dex_paper": 0.10,
        "micro_alpha_paper": 0.10,
    }
    sim_ok = QuantToolset(pkt_ok).simulate_allocation(w_ok)
    assert sim_ok["gross_gain_bps_7d"] < 2.5 * sim_ok["rebalance_cost_bps"]
    assert sim_ok["expected_net_gain_bps_30d"] >= 2.5 * sim_ok["rebalance_cost_bps"]
    assert sim_ok["payback_days"] is not None and sim_ok["payback_days"] <= 14.0
    llm_ok = _StaticLLM(w_ok)
    res_ok = council.run_three_stage_council(pkt_ok, llm_ok, llm_ok, llm_ok)
    assert res_ok.final_decision.action == "REBALANCE"
    assert res_ok.fallback_reason is None

    # 2) Pure tactical rotation failing 7d 2.5x rule -> STILL BLOCKED
    w_tac = {
        "hyperevm_yield_stack": 0.25,
        "tier0_lending_reserve": 0.45,
        "cex_dex_paper": 0.20,
        "micro_alpha_paper": 0.10,
    }
    llm_tac = _StaticLLM(w_tac)
    res_tac = council.run_three_stage_council(pkt_ok, llm_tac, llm_tac, llm_tac)
    assert res_tac.final_decision.action == "HOLD"
    assert res_tac.fallback_reason == "asymmetry_rule_hold"

    # 3) Piggyback rotation: tiny +1% YS bump alongside a large 9% tactical shift (delta_ys < 0.5 * turnover) -> BLOCKED
    w_piggy = {
        "hyperevm_yield_stack": 0.26,
        "tier0_lending_reserve": 0.45,
        "cex_dex_paper": 0.19,
        "micro_alpha_paper": 0.10,
    }
    llm_piggy = _StaticLLM(w_piggy)
    res_piggy = council.run_three_stage_council(pkt_ok, llm_piggy, llm_piggy, llm_piggy)
    assert res_piggy.final_decision.action == "HOLD"
    assert res_piggy.fallback_reason == "asymmetry_rule_hold"

    # 4) Core YS entry with payback_days > 14 -> BLOCKED
    pkt_slow = _make_pkt(ys_apr=10.0, ys_cost_bps=25.0)
    llm_slow = _StaticLLM(w_ok)
    res_slow = council.run_three_stage_council(pkt_slow, llm_slow, llm_slow, llm_slow)
    assert res_slow.final_decision.action == "HOLD"
    assert res_slow.fallback_reason == "asymmetry_rule_hold"


def test_ai_arena_specs_still_load_cleanly() -> None:
    specs = load_portfolio_specs(REPO_CONFIG)
    ai_specs = [s for s in specs if isinstance(s.policy, AiDecisionPolicy)]
    assert len(ai_specs) >= 8


def test_packet_expected_apr_matches_executor_payback_and_champion_parity() -> None:
    from hl_quant.autopilot.expected_returns import estimate_sleeve_expected_apr_pct
    from hl_quant.autopilot.ai_council.providers import _estimate_cost_usd

    daily_rets = [0.005] * 10 + [0.025, 0.03]  # raw annualized ~200%+
    sleeves = {
        "tier0_lending_reserve": {"active": True, "apr_pct": 7.14},
        "xs_funding_vr_paper": {
            "active": True,
            "returns": daily_rets,
            "returns_dt_hours": [24.0] * len(daily_rets),
            "full_returns": daily_rets,
            "full_returns_dt_hours": [24.0] * len(daily_rets),
            "deployed_frac": 0.45,
        },
    }
    cfg = AutopilotConfig(enable_robust_xs_expected_apr=True, xs_expected_apr_z=1.0)
    pkt = packet.build_fund_state_packet(
        sleeves=sleeves,
        state={"net_equity_usd": 250_000.0, "actual_weights": {"tier0_lending_reserve": 1.0}},
        cfg=cfg,
        ts_ms=1_800_000_000_000,
    )
    by_id = {s.sleeve_id: s for s in pkt.sleeves}
    expected_exec = estimate_sleeve_expected_apr_pct(
        "xs_funding_vr_paper", sleeves, cfg=cfg, tier0_apr_pct=7.14
    )
    assert by_id["xs_funding_vr_paper"].expected_apr_pct == pytest.approx(expected_exec)
    assert by_id["xs_funding_vr_paper"].expected_apr_pct < 200.0

    # Arm L (champion) shares the same unified rebalance rules as other Arena arms (PR #425).
    specs = {s.id: s for s in load_portfolio_specs(REPO_CONFIG)}
    champ = specs["arena_ai_champion"]
    claude = specs["arena_llm_claude"]
    assert isinstance(champ.policy, AiDecisionPolicy)
    assert isinstance(claude.policy, AiDecisionPolicy)
    base_cfg = AutopilotConfig(
        max_rebalance_payback_days=14.0,
        min_rebalance_gain_to_cost_ratio=2.0,
        target_weight_ewma_alpha=0.5,
    )
    champ_cfg = champ.policy.configure(base_cfg)
    claude_cfg = claude.policy.configure(base_cfg)
    assert champ_cfg.max_rebalance_payback_days == pytest.approx(claude_cfg.max_rebalance_payback_days)
    assert champ_cfg.min_rebalance_gain_to_cost_ratio == pytest.approx(claude_cfg.min_rebalance_gain_to_cost_ratio)
    assert champ_cfg.target_weight_ewma_alpha == pytest.approx(claude_cfg.target_weight_ewma_alpha)

    # Official API pricing: Opus 5.5 ($4/$20), GPT-6.3 Astra ($8/$40), legacy Opus 4 ($15/$75).
    assert _estimate_cost_usd("claude", 1_000_000, 1_000_000, model="claude-opus-5-5") == pytest.approx(24.0)
    assert _estimate_cost_usd(
        "claude", 1_000_000, 0, model="claude-opus-5-5", cached_input_tokens=1_000_000
    ) == pytest.approx(0.20)
    assert _estimate_cost_usd("gpt", 1_000_000, 1_000_000, model="gpt-6.3-astra") == pytest.approx(48.0)
    assert _estimate_cost_usd(
        "gpt", 1_000_000, 0, model="gpt-6.3-astra", cached_input_tokens=1_000_000
    ) == pytest.approx(0.40)
    assert _estimate_cost_usd("claude", 1_000_000, 1_000_000, model="claude-opus-4-20250514") == pytest.approx(90.0)
