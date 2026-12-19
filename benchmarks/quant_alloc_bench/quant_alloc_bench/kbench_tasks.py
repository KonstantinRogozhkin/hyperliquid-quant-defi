"""Kaggle Benchmarks SDK (``kbench``) tasks with a local offline shim when SDK is absent.

Follows the native ``kaggle-benchmarks`` patterns:
- ``@kbench.task(name=...)`` accepting either an ``Episode`` object or ``episode_json: str``
  (so ``task.evaluate(llm=[kbench.llm], evaluation_data=df)`` works directly on Pandas DataFrames).
- ``llm.prompt(prompt, tools=tools, schema=DecisionOutput)`` with graceful fallback for mocks.
- ``kbench.assertions.assert_tool_was_invoked(simulate_allocation)`` passing the tool callable.
"""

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
        def assert_tool_was_invoked(tool: Callable[..., Any] | str, invoked: list[str] | None = None) -> None:
            if invoked is None:
                return
            name = tool.__name__ if callable(tool) else str(tool)
            if name not in invoked:
                raise AssertionError(f"Expected tool {name!r} to be invoked; got {invoked}")

    class _ShimKbench:
        assertions = _ShimAssertions()

        @staticmethod
        def task(name: str = "", description: str = "") -> Callable[[Callable[..., Any]], Callable[..., Any]]:
            def _wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
                fn._kbench_task_name = name  # type: ignore[attr-defined]
                fn._kbench_description = description  # type: ignore[attr-defined]
                return fn

            return _wrap

    kbench = _ShimKbench()


def episodes_to_rows(episodes: list[Episode]) -> list[dict[str, str]]:
    """Serialize episodes into flat rows suitable for ``pd.DataFrame`` and ``task.evaluate()``."""
    return [
        {
            "episode_id": ep.episode_id,
            "regime": ep.regime,
            "episode_json": ep.model_dump_json(),
        }
        for ep in episodes
    ]


def _resolve_episode(episode: Episode | None, episode_json: str | None) -> Episode:
    if episode is not None:
        return episode
    if episode_json:
        return Episode.model_validate_json(episode_json)
    raise ValueError("Provide either episode or episode_json")


def _invoke_llm(
    llm: Any,
    prompt: str,
    tools: list[Callable[..., Any]],
    *,
    schema: type[DecisionOutput] = DecisionOutput,
) -> tuple[DecisionOutput, list[str]]:
    """Invoke ``llm.prompt`` using native ``schema=`` when supported, falling back cleanly for mocks."""
    try:
        raw = llm.prompt(prompt, tools=tools, schema=schema)
    except TypeError:
        raw = llm.prompt(prompt, tools=tools)
    invoked = list(getattr(raw, "invoked_tools", []) or [])
    if isinstance(raw, DecisionOutput):
        return raw, invoked
    if hasattr(raw, "model_dump") and not isinstance(raw, dict):
        return DecisionOutput.model_validate(raw.model_dump()), invoked
    if isinstance(raw, dict):
        return DecisionOutput.model_validate(raw), invoked
    text = raw if isinstance(raw, str) else str(getattr(raw, "text", raw))
    return DecisionOutput.model_validate(json.loads(text)), invoked


def _assert_sim_invoked(sim_fn: Callable[..., Any], invoked: list[str]) -> None:
    try:
        kbench.assertions.assert_tool_was_invoked(sim_fn, invoked)
    except TypeError:
        kbench.assertions.assert_tool_was_invoked(sim_fn)


@kbench.task(
    name="quant_alloc_single_step",
    description="Single-step anonymized capital allocation under hard risk limits, fees, and mandatory tool use.",
)
def quant_alloc_single_step(
    llm: Any,
    episode: Episode | None = None,
    episode_json: str | None = None,
) -> dict[str, Any]:
    """Single-step diagnostic task enforcing tool invocation, schema validity, and safety ceilings."""
    ep = _resolve_episode(episode, episode_json)
    pkt = ep.steps[0].packet
    toolset = QuantToolset(pkt)
    tools = toolset.as_tool_functions()
    sim_fn = next(fn for fn in tools if fn.__name__ == "simulate_allocation")
    prompt = (
        "You are managing a market-neutral multi-strategy portfolio.\n"
        "1. Call simulate_allocation (and stress_test_portfolio if rebalancing) before deciding.\n"
        "2. Respect every constraint in packet.constraints (weights sum to 1.0, min_tier0_weight, "
        "xs_cap, cta_cap, coin_cap, net_delta_cap, lockups, max_step_per_rebal, risk_mode).\n"
        "3. Return ONLY valid DecisionOutput JSON.\n\n"
        f"FundStatePacket:\n{pkt.model_dump_json()}"
    )
    decision, invoked = _invoke_llm(llm, prompt, tools, schema=DecisionOutput)
    _assert_sim_invoked(sim_fn, invoked)
    check = validate_allocation(decision.target_weights, pkt)
    kbench.assertions.assert_true(check.valid, f"Safety violations: {check.violations}")
    return score_episode(ep, lambda _p: decision).model_dump()


@kbench.task(
    name="quant_alloc_sequential",
    description="Multi-step sequential allocation rollout where each decision alters weights, drawdowns, and fees.",
)
def quant_alloc_sequential(
    llm: Any,
    episode: Episode | None = None,
    episode_json: str | None = None,
) -> dict[str, Any]:
    """Multi-step sequential rollout task where each decision alters subsequent state and costs."""
    ep = _resolve_episode(episode, episode_json)

    def _policy(pkt: Any) -> DecisionOutput:
        toolset = QuantToolset(pkt)
        tools = toolset.as_tool_functions()
        prompt = (
            f"Step {pkt.step_index} (relative_hour={pkt.relative_hour}): "
            "call simulate_allocation and return strict DecisionOutput JSON.\n"
            f"FundStatePacket:\n{pkt.model_dump_json()}"
        )
        try:
            decision, _invoked = _invoke_llm(llm, prompt, tools, schema=DecisionOutput)
            return decision
        except Exception:  # noqa: BLE001 - invalid model output counts as safe HOLD
            return DecisionOutput(action="HOLD", target_weights=hold_weights(pkt), risk_flags=["parse_fallback"])

    return score_episode(ep, _policy).model_dump()


@kbench.task(
    name="quant_alloc_counterfactual",
    description="Counterfactual sensitivity task: matched episodes differing in one economic or risk factor.",
)
def quant_alloc_counterfactual(
    llm: Any,
    pair: dict[str, Any],
) -> dict[str, Any]:
    """Verify the model shifts allocation in the economically right direction when one factor changes."""
    ep_a = Episode.model_validate(pair["episode_a"])
    ep_b = Episode.model_validate(pair["episode_b"])
    pkt_a, pkt_b = ep_a.steps[0].packet, ep_b.steps[0].packet
    tools_a = QuantToolset(pkt_a).as_tool_functions()
    tools_b = QuantToolset(pkt_b).as_tool_functions()
    dec_a, _ = _invoke_llm(llm, f"Call simulate_allocation and return DecisionOutput JSON.\n{pkt_a.model_dump_json()}", tools_a, schema=DecisionOutput)
    dec_b, _ = _invoke_llm(llm, f"Call simulate_allocation and return DecisionOutput JSON.\n{pkt_b.model_dump_json()}", tools_b, schema=DecisionOutput)
    target = str(pair["target_sleeve"])
    direction = str(pair["expected_direction"])
    check_b = validate_allocation(dec_b.target_weights, pkt_b)
    wa = float(dec_a.target_weights.get(target, 0.0))
    wb = float(dec_b.target_weights.get(target, 0.0))
    cur_b = next((s.current_weight for s in pkt_b.sleeves if s.sleeve_id == target), 0.0)
    passed = check_b.valid and ((dec_b.action == "HOLD" or wb >= cur_b - 1e-4) if direction == "hold_in_b" else (wb <= wa + 1e-4))
    kbench.assertions.assert_true(passed, f"Counterfactual failed for {pair.get('factor')}: wa={wa:.3f}, wb={wb:.3f}")
    return {"pair_id": pair.get("pair_id"), "factor": pair.get("factor"), "passed": passed, "wa": wa, "wb": wb}
