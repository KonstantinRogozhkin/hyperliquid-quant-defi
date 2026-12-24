"""AI Arena findings of the 2026-12-24 audit: quarter-end fees, a silent incumbent, a missing baseline, cut answers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from hl_quant.autopilot.ai_council import providers
from hl_quant.autopilot.ai_council.champion import INCUMBENT_OUTAGE_GRACE_MS, select_arena_champion
from hl_quant.autopilot.portfolios.cohort import AI_ARENA_COHORT, AI_ARENA_COHORT_RESETS_MS, write_ai_arena_summary
from hl_quant.autopilot.portfolios.excess import COST_COLUMNS
from hl_quant.autopilot.portfolios.spec import load_portfolio_specs
from hl_quant.common.io import write_json_atomic
from hl_quant.common.portfolio_store import cohort_summary_path, portfolio_store

HOUR = 3_600_000
RESET = AI_ARENA_COHORT_RESETS_MS[-1]
SPECS = [s for s in load_portfolio_specs(Path(__file__).resolve().parents[1] / "config") if s.cohort == AI_ARENA_COHORT]
BY_ARM = {s.arm: s for s in SPECS}


def _book(root: Path, arm: str, hours: int, *, accrued: float, paid_at: dict[int, float] | None = None, unpriced: int = 0) -> None:
    ts = [RESET - HOUR + i * HOUR for i in range(hours + 2)]
    frame = pd.DataFrame({"tick_ms": ts, "net_equity_usd": 250_000.0, "tier0_lending_apr_pct": 0.0, "config_hash": "v",
                          **dict.fromkeys(COST_COLUMNS, 0.0), "overlay_rebal_cost_usd": 0.0})  # fmt: skip
    for hour, usd in (paid_at or {}).items():
        frame.loc[frame["tick_ms"] == RESET + hour * HOUR, "fund_crystallized_fee_usd"] = usd
    store = portfolio_store(root, BY_ARM[arm].id)
    write_json_atomic(store.state, {"last_tick_ms": ts[-1], "starting_capital_usd": 250_000.0,
                                    "net_equity_usd": 250_000.0, "accrued_perf_fee_usd": accrued})  # fmt: skip
    write_json_atomic(store.cost_stress, {"rotation_usd": 0.0, "unpriced_ticks": unpriced})
    frame.to_parquet(store.ticks, index=False)


def _costs(root: Path, arm: str = "E") -> float:
    summary = write_ai_arena_summary(root, [BY_ARM["A"], BY_ARM["E"]])
    assert summary is not None
    return float(summary["profiles"][arm]["fund_costs_usd"])


def test_quarter_end_does_not_bring_back_the_fee_from_before_the_reset(tmp_path: Path) -> None:
    _book(tmp_path, "A", 1, accrued=0.0)
    _book(tmp_path, "E", 1, accrued=100.0)
    assert _costs(tmp_path) == pytest.approx(0.0)
    _book(tmp_path, "E", 5, accrued=190.0)
    assert _costs(tmp_path) == pytest.approx(90.0)
    _book(tmp_path, "E", 6, accrued=0.0, paid_at={6: 190.0})  # January 1: the accrual is paid
    assert _costs(tmp_path) == pytest.approx(90.0)
    _book(tmp_path, "E", 7, accrued=7.0, paid_at={6: 190.0})
    assert _costs(tmp_path) == pytest.approx(97.0)


def test_an_arm_that_missed_the_first_summary_gets_its_own_baselines(tmp_path: Path) -> None:
    _book(tmp_path, "A", 1, accrued=0.0)
    assert write_ai_arena_summary(tmp_path, [BY_ARM["A"], BY_ARM["E"]])
    _book(tmp_path, "E", 2, accrued=60.0, unpriced=1)
    assert _costs(tmp_path) == pytest.approx(0.0)
    _book(tmp_path, "E", 3, accrued=65.0, unpriced=1)
    assert _costs(tmp_path) == pytest.approx(5.0)
    summary = write_ai_arena_summary(tmp_path, [BY_ARM["A"], BY_ARM["E"]])
    assert summary is not None and summary["profiles"]["E"]["unpriced_cost_ticks"] == 0


NOW = 1_800_000_000_000
W_F = {"hyperevm_yield_stack": 0.45, "tier0_lending_reserve": 0.15, "cex_dex_paper": 0.40}
W_G = {"hyperevm_yield_stack": 0.45, "tier0_lending_reserve": 0.35, "cex_dex_paper": 0.20}


def _profiles(root: Path, **scores: float) -> None:
    rows = {
        arm: {"daily_excess_usd": [1.0] * 16, "excess_usd": s, "double_cost_excess_usd": s, "max_drawdown_pct": 0.1}
        for arm, s in scores.items()
    }
    write_json_atomic(cohort_summary_path(root, AI_ARENA_COHORT), {"profiles": rows})


def _decision(root: Path, arm: str, weights: dict[str, float], now: int, **extra: Any) -> None:
    doc = {"valid_until_ms": now + 18 * HOUR, "safety_passed": True, "action": "REBALANCE", "weights": weights, **extra}
    write_json_atomic(root / "hl_ai_council" / "decisions" / BY_ARM[arm].id / "latest.json", doc)


def _select(root: Path, now: int) -> Any:
    champion = BY_ARM["L"]
    others = [s for s in SPECS if s.id != champion.id]
    return select_arena_champion(root, portfolio_id=champion.id, policy=champion.policy, candidate_specs=others, now_ms=now)  # type: ignore[arg-type]


def test_a_provider_error_does_not_cost_the_incumbent_its_title(tmp_path: Path) -> None:
    _profiles(tmp_path, A=10.0, F=300.0, G=120.0)
    _decision(tmp_path, "F", W_F, NOW)
    _decision(tmp_path, "G", W_G, NOW)
    assert _select(tmp_path, NOW).selected_portfolio_id == BY_ARM["F"].id

    later = NOW + 6 * HOUR
    _decision(tmp_path, "F", W_G, later, action="HOLD", fallback_reason="provider_error:ReadTimeout")
    _decision(tmp_path, "G", W_G, later)
    held = _select(tmp_path, later)
    assert (held.selected_portfolio_id, held.reason, held.action) == (BY_ARM["F"].id, "incumbent_retained", "HOLD")
    assert held.weights == pytest.approx(W_F)  # its last own decision, not the error fallback
    assert held.state["switched_at_ms"] == NOW

    # An outage longer than the grace period does hand the title over.
    much_later = NOW + INCUMBENT_OUTAGE_GRACE_MS + HOUR
    _decision(tmp_path, "F", W_G, much_later, action="HOLD", fallback_reason="provider_error:ReadTimeout")
    _decision(tmp_path, "G", W_G, much_later)
    assert _select(tmp_path, much_later).selected_portfolio_id == BY_ARM["G"].id


def test_losing_on_results_still_replaces_a_silent_incumbent(tmp_path: Path) -> None:
    _profiles(tmp_path, A=10.0, F=300.0, G=120.0)
    _decision(tmp_path, "F", W_F, NOW)
    _decision(tmp_path, "G", W_G, NOW)
    _select(tmp_path, NOW)
    _profiles(tmp_path, A=10.0, F=5.0, G=120.0)
    _decision(tmp_path, "F", W_F, NOW, fallback_reason="provider_error:ReadTimeout")
    assert _select(tmp_path, NOW + HOUR).selected_portfolio_id == BY_ARM["G"].id


def test_no_champion_without_the_baseline(tmp_path: Path) -> None:
    _profiles(tmp_path, F=30.0)
    _decision(tmp_path, "F", W_F, NOW)
    assert _select(tmp_path, NOW).selected_portfolio_id is None


@pytest.mark.parametrize(("reason", "error"), [("max_tokens", "AnswerTruncated"), ("refusal", "AnswerRefused")])
def test_cut_or_refused_claude_answer_is_a_provider_error(monkeypatch: pytest.MonkeyPatch, reason: str, error: str) -> None:
    sent: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.content)
        return httpx.Response(200, json={"stop_reason": reason, "content": [{"type": "text", "text": '{"action": "HO'}]})

    monkeypatch.setattr(providers, "make_client", lambda **_: httpx.Client(transport=httpx.MockTransport(handler)))
    client = providers.AnthropicClient(provider="claude", api_key="k", model="claude-opus-5-5")
    monkeypatch.setattr(providers, "_tool_map", lambda _: {})
    res = client.generate_with_tools(system_prompt="s", user_prompt="u", toolset=None)  # type: ignore[arg-type]
    assert res.error == error
    assert not res.parsed_json
    assert b'"max_tokens":16000' in sent[0].replace(b" ", b"")
