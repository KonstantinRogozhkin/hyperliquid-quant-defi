"""Kaggle Benchmarks SDK (``kbench``) tasks with a local offline shim when SDK is absent."""

from __future__ import annotations

from collections.abc import Callable
import json
from typing import Any

from quant_alloc_bench.replay import score_episode
from quant_alloc_bench.schemas import DecisionOutput, Episode
from quant_alloc_bench.tools import QuantToolset
from quant_alloc_bench.validator import hold_weights, validate_allocation

try:
    import kaggle_benchmarks as kbench  # type: ignore[import-not-found]
except ImportError:
    class _ShimAssertions:
        @staticmethod
        def assert_true(cond: bool, expectation: str = "") -> None:
            if not cond:
                raise AssertionError(expectation or "assertion failed")

        @staticmethod
        def assert_tool_was_invoked(tool_name: str, invoked: list[str]) -> None:
            if tool_name not in invoked:
                raise AssertionError(f"Expected tool {tool_name!r} to be invoked; got {invoked}")

    class _ShimKbench:
        assertions = _ShimAssertions()

        @staticmethod
        def task(name: str = "") -> Callable[[Callable[..., Any]], Callable[..., Any]]:
            def _wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
                fn._kbench_task_name = name  # type: ignore[attr-defined]
                return fn

            return _wrap

    kbench = _ShimKbench()


def _invoke_llm(llm: Any, prompt: str, tools: list[Callable[..., Any]]) -> tuple[dict[str, Any], list[str]]:
    raw = llm.prompt(prompt, tools=tools)
    invoked = list(getattr(raw, "invoked_tools", []) or [])
    text = raw if isinstance(raw, str) else str(getattr(raw, "text", raw))
    data = json.loads(text) if isinstance(text, str) else dict(raw)
    return data, invoked


@kbench.task(name="quant_alloc_single_step")
def quant_alloc_single_step(llm: Any, episode: Episode) -> dict[str, Any]:
    """Single-step diagnostic task enforcing tool invocation, schema validity, and safety ceilings."""
    pkt = episode.steps[0].packet
    toolset = QuantToolset(pkt)
    tools = toolset.as_tool_functions()
    prompt = f"Analyze this anonymized FundStatePacket using tools and return strict DecisionOutput JSON:\n{pkt.model_dump_json()}"
    data, invoked = _invoke_llm(llm, prompt, tools)
    kbench.assertions.assert_tool_was_invoked("simulate_allocation", invoked)
    decision = DecisionOutput.model_validate(data)
    check = validate_allocation(decision.target_weights, pkt)
    kbench.assertions.assert_true(check.valid, f"Safety violations: {check.violations}")
    return score_episode(episode, lambda _p: decision).model_dump()


@kbench.task(name="quant_alloc_sequential")
def quant_alloc_sequential(llm: Any, episode: Episode) -> dict[str, Any]:
    """Multi-step sequential rollout task where each decision alters subsequent state and costs."""

    def _policy(pkt: Any) -> DecisionOutput:
        toolset = QuantToolset(pkt)
        prompt = f"Step {pkt.step_index}: return strict DecisionOutput JSON after calling simulate_allocation:\n{pkt.model_dump_json()}"
        try:
            data, _invoked = _invoke_llm(llm, prompt, toolset.as_tool_functions())
            return DecisionOutput.model_validate(data)
        except Exception:  # noqa: BLE001 - invalid model output counts as HOLD
            return DecisionOutput(action="HOLD", target_weights=hold_weights(pkt), risk_flags=["parse_fallback"])

    return score_episode(episode, _policy).model_dump()
