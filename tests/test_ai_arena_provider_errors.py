"""AI Arena: provider errors keep their HTTP status, and a provider-error-only arm can't lead the board."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from hl_quant.autopilot.ai_council.arena_view import build_ai_arena_payload
from hl_quant.autopilot.ai_council.providers import describe_provider_error
from hl_quant.autopilot.portfolios import load_portfolio_specs
from hl_quant.autopilot.portfolios.cohort import AI_ARENA_COHORT
from hl_quant.common.io import write_json_atomic
from hl_quant.common.portfolio_store import cohort_summary_path

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config"
DAY_MS = 86_400_000
DAY0 = 20_440  # arbitrary UTC day number


def _status_error(status: int, body: object, *, url: str = "https://example.invalid/v1/x?key=SECRET") -> httpx.HTTPStatusError:
    request = httpx.Request("POST", url)
    content = body if isinstance(body, bytes) else json.dumps(body).encode()
    response = httpx.Response(status, request=request, content=content)
    return httpx.HTTPStatusError("boom SECRET", request=request, response=response)


def test_describe_provider_error_keeps_status_and_code_only() -> None:
    gemini = _status_error(429, {"error": {"code": 429, "message": "spend cap SECRET", "status": "RESOURCE_EXHAUSTED"}})
    assert describe_provider_error(gemini) == "HTTPStatusError:429:RESOURCE_EXHAUSTED"

    anthropic = _status_error(401, {"type": "error", "error": {"type": "authentication_error", "message": "bad key"}})
    assert describe_provider_error(anthropic) == "HTTPStatusError:401:authentication_error"

    openai = _status_error(429, {"error": {"code": "insufficient_quota", "type": "insufficient_quota", "message": "x"}})
    assert describe_provider_error(openai) == "HTTPStatusError:429:insufficient_quota"

    not_json = _status_error(503, b"<html>Service Unavailable</html>")
    assert describe_provider_error(not_json) == "HTTPStatusError:503"

    hostile = _status_error(400, {"error": {"status": "INVALID ARGUMENT <script>key=SECRET</script>"}})
    label = describe_provider_error(hostile)
    assert label.startswith("HTTPStatusError:400:")
    assert "<" not in label and " " not in label and "=" not in label

    assert describe_provider_error(TimeoutError()) == "TimeoutError"
    for value in (gemini, anthropic, openai, not_json):
        assert "SECRET" not in describe_provider_error(value)


def _profile(excess_by_day: dict[int, float]) -> dict[str, object]:
    days = sorted(excess_by_day)
    return {
        "excess_usd": round(sum(excess_by_day.values()), 4),
        "double_cost_excess_usd": round(sum(excess_by_day.values()), 4),
        "max_drawdown_pct": 0.1,
        "daily_excess_usd": [excess_by_day[d] for d in days],
        "daily_intervals": [[d * DAY_MS, (d + 1) * DAY_MS - 60_000] for d in days],
    }


def _write_audit(data_root: Path, portfolio_id: str, reasons: list[str | None]) -> None:
    path = data_root / "hl_ai_council" / "decisions" / portfolio_id / "audit.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({"action": "HOLD" if r else "REBALANCE", "fallback_reason": r, "safety_passed": True})
        for r in reasons
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_provider_error_only_arm_cannot_lead_and_window_is_common(tmp_path: Path) -> None:
    specs = load_portfolio_specs(REPO_CONFIG)
    profiles = {
        # Baseline and most arms started on DAY0 and lost on that first day.
        "A": _profile({DAY0: -170.0, DAY0 + 1: -90.0, DAY0 + 2: 60.0}),
        "F": _profile({DAY0: -170.0, DAY0 + 1: -80.0, DAY0 + 2: 70.0}),
        # Gemini Helium started a day later and never got an answer from its provider.
        "K": _profile({DAY0 + 1: 230.0, DAY0 + 2: 95.0}),
        # A late starter that does decide: it should win only on the days everyone shares.
        "G": _profile({DAY0 + 1: 10.0, DAY0 + 2: 120.0}),
    }
    write_json_atomic(cohort_summary_path(tmp_path, AI_ARENA_COHORT), {"status": "collecting", "profiles": profiles})
    _write_audit(tmp_path, "arena_llm_gemini_helium", ["provider_error:HTTPStatusError"] * 4)
    _write_audit(tmp_path, "arena_llm_claude", [None, None])
    _write_audit(tmp_path, "arena_llm_gpt", [None, "provider_error:HTTPStatusError:429:RESOURCE_EXHAUSTED"])

    payload = build_ai_arena_payload(tmp_path, [], specs)
    assert payload is not None
    by_id = {p["id"]: p for p in payload["participants"]}

    helium = by_id["arena_llm_gemini_helium"]
    assert helium["excess_usd"] == 325.0  # still shown on the board...
    assert helium["leader_eligible"] is False  # ...but it never allocated, so it can't lead
    assert helium["leader_block_reason"] == "provider_errors_only"
    assert helium["provider_errors"] == 4
    assert helium["last_fallback_reason"] == "provider_error:HTTPStatusError"

    gpt = by_id["arena_llm_gpt"]
    assert gpt["leader_eligible"] is True
    assert gpt["provider_errors"] == 1
    assert gpt["last_fallback_reason"] == "provider_error:HTTPStatusError:429:RESOURCE_EXHAUSTED"

    # Common window = DAY0+1..DAY0+2: G = 130, F = -10, A = -30.
    assert payload["leader_id"] == "arena_llm_gpt"
    assert payload["leader_score_usd"] == 130.0
    assert payload["leader_window_days"] == 2

    # An LLM arm with no recorded decisions at all is not a leader either.
    assert by_id["arena_llm_gemini"]["leader_block_reason"] == "no_decisions"


def test_champion_all_fallbacks_and_majority_fallback_llm_cannot_lead(tmp_path: Path) -> None:
    specs = load_portfolio_specs(REPO_CONFIG)
    profiles = {
        "A": _profile({DAY0: 10.0, DAY0 + 1: 20.0}),
        "L": _profile({DAY0: 500.0, DAY0 + 1: 400.0}),
        "K": _profile({DAY0: 300.0, DAY0 + 1: 250.0}),
    }
    write_json_atomic(cohort_summary_path(tmp_path, AI_ARENA_COHORT), {"status": "collecting", "profiles": profiles})
    _write_audit(tmp_path, "arena_ai_champion", ["fallback_collecting"] * 15)
    _write_audit(
        tmp_path,
        "arena_llm_gemini_helium",
        [None] * 4 + ["provider_error:HTTPStatusError"] * 10 + ["empty_or_invalid_json"],
    )

    payload = build_ai_arena_payload(tmp_path, [], specs)
    assert payload is not None
    by_id = {p["id"]: p for p in payload["participants"]}

    champ = by_id["arena_ai_champion"]
    assert champ["leader_eligible"] is False
    assert champ["leader_block_reason"] == "fallbacks_only"

    helium = by_id["arena_llm_gemini_helium"]
    assert helium["leader_eligible"] is False
    assert helium["leader_block_reason"] == "majority_fallbacks"

    assert payload["leader_id"] == "arena_fixed_v2"
    assert payload["leader_score_usd"] == 30.0


def test_common_day_delta_clean_hold_rate_repricing_and_word_truncation(tmp_path: Path) -> None:
    specs = load_portfolio_specs(REPO_CONFIG)
    profiles = {
        # Baseline A lost -$500 on DAY0, made +$750 on DAY0+1..DAY0+2 (total +$250).
        "A": _profile({DAY0: -500.0, DAY0 + 1: 682.68, DAY0 + 2: 67.44}),
        # Late starter K skipped DAY0, made +$126.41 on DAY0+1..DAY0+2 (total +$126.41).
        # Full-track difference would look better than common-day delta (-$623.71).
        "K": _profile({DAY0 + 1: 35.09, DAY0 + 2: 91.32}),
    }
    write_json_atomic(cohort_summary_path(tmp_path, AI_ARENA_COHORT), {"status": "collecting", "profiles": profiles})

    # Audit with 11 fallback HOLDs, 2 voluntary HOLDs, 2 REBALANCE -> clean HOLD % = 2/4 = 50.0%.
    audit_path = tmp_path / "hl_ai_council" / "decisions" / "arena_llm_claude" / "audit.jsonl"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    long_rationale = "Allocation keeps defensive exposure while monitoring cross-sectional spreads " * 25
    docs = (
        [
            {
                "action": "HOLD",
                "fallback_reason": "provider_error:HTTPStatusError:429",
                "safety_passed": True,
                "total_cost_usd": 0.0,
                "stages": [],
            }
            for _ in range(11)
        ]
        + [
            {
                "action": "HOLD",
                "fallback_reason": None,
                "safety_passed": True,
                "total_cost_usd": 0.90,  # stale legacy Opus 4 cost ($15/$75)
                "decision": {"rationale_summary": long_rationale},
                "stages": [
                    {
                        "stage": "claude:claude-opus-5-5",
                        "provider": "claude",
                        "model": "claude-opus-5-5",
                        "input_tokens": 10_000,
                        "output_tokens": 10_000,
                        "estimated_cost_usd": 0.90,
                        "decision": {"rationale_summary": long_rationale},
                    }
                ],
            }
            for _ in range(2)
        ]
        + [
            {
                "action": "REBALANCE",
                "fallback_reason": None,
                "safety_passed": True,
                "total_cost_usd": 0.0,
                "stages": [],
            }
            for _ in range(2)
        ]
    )
    audit_path.write_text("\n".join(json.dumps(d) for d in docs) + "\n", encoding="utf-8")
    write_json_atomic(
        tmp_path / "hl_ai_council" / "decisions" / "arena_llm_claude" / "latest.json",
        docs[11],
    )

    payload = build_ai_arena_payload(tmp_path, [], specs)
    assert payload is not None
    by_id = {p["id"]: p for p in payload["participants"]}

    assert by_id["arena_llm_gemini_helium"]["delta_vs_baseline_usd"] == round(
        (35.09 + 91.32) - (682.68 + 67.44), 2
    )
    claude = by_id["arena_llm_claude"]
    assert claude["hold_rate_pct"] == 50.0
    # 2 paid decisions * (10k * $4 + 10k * $20) / 1e6 = 2 * $0.24 = $0.48 (not $1.80)
    assert claude["api_cost_usd"] == 0.48
    assert claude["latest_decision"]["total_cost_usd"] == 0.24
    # Truncated cleanly at word boundary with ellipsis.
    summary = claude["latest_decision"]["rationale_summary"]
    assert summary.endswith("…")
    assert summary.endswith("spreads…") or summary.endswith("while…") or " …" not in summary

    # Cached input tokens preserve their discounted rate when repricing stages.
    cached_doc = {
        "action": "REBALANCE",
        "fallback_reason": None,
        "safety_passed": True,
        "total_cost_usd": 0.44,
        "stages": [
            {
                "stage": "gpt:gpt-6.3-astra@xhigh",
                "provider": "gpt",
                "model": "gpt-6.3-astra",
                "input_tokens": 100_000,
                "cached_input_tokens": 80_000,
                "output_tokens": 0,
                "estimated_cost_usd": 0.44,
                "decision": {"rationale_summary": "ok"},
            }
        ],
    }
    gpt_audit = tmp_path / "hl_ai_council" / "decisions" / "arena_llm_gpt" / "audit.jsonl"
    gpt_audit.parent.mkdir(parents=True, exist_ok=True)
    gpt_audit.write_text(json.dumps(cached_doc) + "\n", encoding="utf-8")
    payload2 = build_ai_arena_payload(tmp_path, [], specs)
    assert payload2 is not None
    gpt = next(p for p in payload2["participants"] if p["id"] == "arena_llm_gpt")
    # 20k * $8/1M + 80k * $0.40/1M = $0.16 + $0.032 = $0.192
    assert gpt["api_cost_usd"] == 0.192
