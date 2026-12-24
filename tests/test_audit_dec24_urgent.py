"""Time-bound findings of the 2026-12-24 audit: session holidays, CrowdCent row order and queue, Arena rules."""

from __future__ import annotations

from datetime import date, datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from hl_quant.apps.crowdcent.macro import MACRO_REGIME_COLS, merge_macro_features
from hl_quant.apps.crowdcent.v3_pipeline import _submitted_slots_for_current_period
from hl_quant.autopilot.ai_council.council import CouncilRunResult, _parse_decision, run_median_blend
from hl_quant.autopilot.ai_council.packet import FundStatePacket, RiskConstraintsPacket, SleeveStateRow, build_fund_state_packet
from hl_quant.autopilot.ai_council.validator import DecisionOutput, hold_weights, validate_allocation
from hl_quant.autopilot.caps import _enforce_post_ewma_hard_caps
from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.portfolios.spec import PortfolioConfigError, load_portfolio_specs, parse_portfolio
from hl_quant.autopilot.risk_budget import MAX_ACTIVE_SLEEVE_WEIGHT
from hl_quant.domain.instruments import (
    KRX_HOLIDAYS,
    classify_ny_tradfi_session,
    is_hip3_underlying_off_hours,
    nyse_early_closes,
    nyse_holidays,
)

ROOT = Path(__file__).resolve().parents[1]
YS, T0 = "hyperevm_yield_stack", "tier0_lending_reserve"


def _ms(*utc: int) -> int:
    return int(datetime(*utc, tzinfo=timezone.utc).timestamp() * 1000)  # type: ignore[misc]


# ------------------------------------------------------------------ session calendar


def test_nyse_holidays_match_the_published_2026_2028_calendar() -> None:
    # https://www.nyse.com/trade/hours-calendars
    assert sorted(nyse_holidays(2026)) == [
        date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16), date(2026, 4, 3), date(2026, 5, 25),
        date(2026, 6, 19), date(2026, 7, 3), date(2026, 9, 7), date(2026, 11, 26), date(2026, 12, 25),
    ]  # fmt: skip
    assert sorted(nyse_holidays(2027)) == [
        date(2027, 1, 1), date(2027, 1, 18), date(2027, 2, 15), date(2027, 3, 26), date(2027, 5, 31),
        date(2027, 6, 18), date(2027, 7, 5), date(2027, 9, 6), date(2027, 11, 25), date(2027, 12, 24),
    ]  # fmt: skip
    assert date(2027, 12, 31) not in nyse_holidays(2027) | nyse_holidays(2028)  # Jan 1, 2028 is a Saturday
    assert nyse_early_closes(2026) == {date(2026, 11, 27), date(2026, 12, 24)}
    assert nyse_early_closes(2027) == {date(2027, 11, 26)}
    assert nyse_early_closes(2028) == {date(2028, 7, 3), date(2028, 11, 24)}


@pytest.mark.parametrize(
    ("utc", "session"),
    [
        ((2026, 12, 23, 15, 0), "NY_REGULAR"),
        ((2026, 12, 24, 17, 59), "NY_REGULAR"),  # 12:59 ET
        ((2026, 12, 24, 18, 0), "US_AFTERHOURS"),  # 13:00 ET, early close
        ((2026, 12, 24, 22, 0), "US_WEEKEND"),  # 17:00 ET, late trading is over
        ((2026, 12, 25, 2, 30), "US_WEEKEND"),  # 21:30 ET on the eve: no overnight session into a holiday
        ((2026, 12, 25, 15, 30), "US_WEEKEND"),
        ((2026, 12, 28, 15, 30), "NY_REGULAR"),
        ((2027, 1, 1, 15, 30), "US_WEEKEND"),
        ((2027, 1, 19, 1, 30), "US_WEEKEND"),  # MLK Monday 20:30 ET, before the reopening
        ((2027, 1, 19, 2, 30), "US_OVERNIGHT"),  # 21:30 ET: Tuesday's session is open
    ],
)
def test_holidays_close_the_us_session(utc: tuple[int, ...], session: str) -> None:
    assert classify_ny_tradfi_session(_ms(*utc)) == session


def test_holiday_blocks_entries_on_us_and_krx_underlyings() -> None:
    noon_et = _ms(2026, 12, 25, 17, 0)
    assert is_hip3_underlying_off_hours("xyz:NVDA", noon_et)
    assert not is_hip3_underlying_off_hours("xyz:GOLD", noon_et)
    for day in ((2026, 12, 25), (2026, 12, 31)):
        assert is_hip3_underlying_off_hours("xyz:SKHX", _ms(*day, 2, 0))  # 11:00 KST
    assert not is_hip3_underlying_off_hours("xyz:SKHX", _ms(2026, 12, 30, 2, 0))


def test_krx_holidays_match_the_published_2027_calendar() -> None:
    # https://global.krx.co.kr/contents/GLB/05/0501/0501110000/GLB0501110000.jsp
    published = [
        "Fri 01-01", "Mon 02-08", "Tue 02-09", "Mon 03-01", "Mon 05-03", "Wed 05-05", "Thu 05-13", "Mon 07-19",
        "Mon 08-16", "Tue 09-14", "Wed 09-15", "Thu 09-16", "Mon 10-04", "Mon 10-11", "Mon 12-27", "Fri 12-31",
    ]  # fmt: skip
    assert [d.strftime("%a %m-%d") for d in sorted(KRX_HOLIDAYS) if d.year == 2027] == published
    seollal, day_after = _ms(2027, 2, 9, 2, 0), _ms(2027, 2, 10, 2, 0)  # 11:00 KST
    assert is_hip3_underlying_off_hours("xyz:SKHX", seollal)
    assert not is_hip3_underlying_off_hours("xyz:SKHX", day_after)


# ------------------------------------------------------------------ CrowdCent


@pytest.mark.parametrize("n_dates", [1, 7])
def test_macro_merge_keeps_the_row_order(n_dates: int) -> None:
    n = 180
    dates = pd.to_datetime("2026-12-22") - pd.to_timedelta(np.arange(n) % n_dates, unit="D")
    df = pd.DataFrame({"id": [f"c{i}" for i in range(n)], "date": dates, "x": np.arange(n, dtype=float)}, index=range(500, 500 + n))
    panel = pd.DataFrame({"date": pd.date_range("2026-12-01", "2026-12-23")})
    for k, col in enumerate(MACRO_REGIME_COLS):
        panel[col] = np.arange(len(panel), dtype=float) + k
    out, added = merge_macro_features(df, panel, interaction_cols=("x",))
    assert out["id"].tolist() == df["id"].tolist()
    assert out.index.equals(df.index)
    assert not [c for c in out.columns if c.startswith("__")]
    assert set(MACRO_REGIME_COLS) <= set(added)
    by_date = panel.set_index("date")[MACRO_REGIME_COLS[0]]
    assert out[MACRO_REGIME_COLS[0]].tolist() == [by_date[d] for d in df["date"]]


class _Client:
    def __init__(self, slots: list[int], release: str) -> None:
        self._subs, self._release = [{"slot": s} for s in slots], release

    def list_submissions(self, period: str | None = None) -> list[dict[str, Any]]:
        assert period == "current"
        return self._subs

    def get_inference_data(self, release_date: str) -> dict[str, Any]:
        return {"release_date": self._release}


def test_queued_copies_of_yesterday_do_not_take_the_slots(tmp_path: Path) -> None:
    def receipt(slot: int, day: str) -> None:
        doc = {"slot": slot, "receipt": {"inference_data_release_date": f"{day}T14:00:52.083321Z"}}
        (tmp_path / f"last_submission_slot{slot}.json").write_text(json.dumps(doc), encoding="utf-8")

    receipt(1, "2026-12-23")
    receipt(2, "2026-12-24")
    client: Any = _Client([1, 2, 3], "2026-12-24T14:00:10Z")
    # 1: our own copy of yesterday; 2: sent today; 3: filled elsewhere, no receipt here.
    assert _submitted_slots_for_current_period(client, tmp_path) == {2, 3}
    same_day: Any = _Client([1, 2, 3], "2026-12-23T14:00:52Z")
    assert _submitted_slots_for_current_period(same_day, tmp_path) == {1, 2, 3}


# ------------------------------------------------------------------ AI Arena


ACTIVE = ("cex_dex_paper", "micro_alpha_paper", "promoted_alpha_pool_paper", "xs_funding_vr_paper", "xs_clv_pressure_paper")
ASK = {
    YS: 0.45, T0: 0.10, "cex_dex_paper": 0.15, "micro_alpha_paper": 0.05,
    "promoted_alpha_pool_paper": 0.10, "xs_funding_vr_paper": 0.05, "xs_clv_pressure_paper": 0.10,
}  # fmt: skip


def _sleeves(**dd: float) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {
        k: {"active": True, "equity_usd": 10_000.0, "starting_capital_usd": 10_000.0, "trailing_dd_pct": dd.get(k, 0.0)}
        for k in ACTIVE
    }
    out[T0] = {"active": True, "apr_pct": 5.9, "yield_stack_healthy": True, "yield_stack_apr_pct": 10.0}
    out[YS] = {"active": True, "apr_pct": 10.0}
    return out


def _arena() -> dict[str, Any]:
    return {s.arm: s for s in load_portfolio_specs(ROOT / "config") if s.cohort == "ai_arena"}


def _prod_like_cfg() -> AutopilotConfig:
    return AutopilotConfig(max_yield_stack_weight=0.55, max_xs_clv_pressure_weight=0.0, min_tier0_reserve_weight=0.10)


def test_every_model_arm_gets_the_weights_its_validator_accepts() -> None:
    sleeves = _sleeves()
    for arm in "EFGHIJK":
        spec = _arena()[arm]
        cfg = spec.policy.configure(_prod_like_cfg())
        packet = build_fund_state_packet(
            sleeves=sleeves, state={"actual_weights": ASK}, cfg=cfg, policy=spec.policy, ts_ms=_ms(2026, 12, 25, 7),
            allowed_sleeves=spec.policy.selection.allowed,
        )  # fmt: skip
        assert validate_allocation(ASK, packet).valid
        done = _enforce_post_ewma_hard_caps(dict(ASK), sleeves, cfg=cfg, internal_hlp_share=0.0, floors={}, cusum_budget_scales={})
        for key, weight in ASK.items():
            assert done.get(key, 0.0) == pytest.approx(weight, abs=1e-6), (arm, key)


def test_formula_and_champion_arms_use_their_own_caps() -> None:
    arms = _arena()
    for arm, cap in (("B", 0.20), ("C", 0.20), ("D", 0.20)):
        caps = dict(arms[arm].policy.configure(_prod_like_cfg()).fixed_sleeve_caps)
        assert caps == {k: cap for k in arms[arm].policy.selection.allowed}
    champion = dict(arms["L"].policy.configure(_prod_like_cfg()).fixed_sleeve_caps)
    assert champion["cex_dex_paper"] == pytest.approx(0.27)
    assert champion["xs_clv_pressure_paper"] == pytest.approx(0.12)
    assert set(champion) == set(arms["L"].policy.selection.allowed)


def test_portfolios_outside_the_arena_keep_their_caps_and_epoch() -> None:
    specs = {s.id: s for s in load_portfolio_specs(ROOT / "config")}
    for name in ("max_sharpe", "risk_parity", "evidence", "trial_d"):
        policy = specs[name].policy
        assert policy is not None
        assert policy.configure(AutopilotConfig()).fixed_sleeve_caps == ()
        assert "own_sleeve_caps" not in policy.epoch_fields()


def test_own_sleeve_caps_flag_is_validated() -> None:
    doc = {
        "id": "x_test", "name": "X", "runner": "virtual", "risk_profile": "neutral",
        "allocator": {"type": "max_sharpe", "params": {"own_sleeve_caps": True}},
    }  # fmt: skip
    with pytest.raises(PortfolioConfigError, match="needs selection.allowed"):
        parse_portfolio(doc, "x")
    doc["allocator"]["params"]["own_sleeve_caps"] = 1  # type: ignore[index]
    with pytest.raises(PortfolioConfigError, match="must be true or false"):
        parse_portfolio(doc, "x")


def test_a_braked_sleeve_is_named_in_the_packet_and_in_the_validator() -> None:
    spec = _arena()["F"]
    cfg = spec.policy.configure(_prod_like_cfg())
    sleeves = _sleeves(cex_dex_paper=cfg.sleeve_dd_stop_pct + 1.0)
    packet = build_fund_state_packet(
        sleeves=sleeves, state={"actual_weights": {T0: 1.0}}, cfg=cfg, policy=spec.policy, ts_ms=_ms(2026, 12, 25, 7),
        allowed_sleeves=spec.policy.selection.allowed,
    )  # fmt: skip
    rows = {s.sleeve_id: s for s in packet.sleeves}
    assert rows["cex_dex_paper"].max_weight == 0.0
    assert rows["micro_alpha_paper"].max_weight is None
    check = validate_allocation({T0: 0.95, "cex_dex_paper": 0.05}, packet)
    assert any(v.startswith("active_sleeve_above_cap:cex_dex_paper") for v in check.violations)


def _packet(weights: dict[str, float]) -> FundStatePacket:
    kind = {YS: "passive_fixed", T0: "passive_reserve"}
    rows = [
        SleeveStateRow(
            sleeve_id=k, asset_class=kind.get(k, "carry_arb"), current_weight=v,
            is_passive=k in kind, is_xs_cluster=k.startswith("xs_"),
        )  # type: ignore[arg-type]
        for k, v in weights.items()
    ]  # fmt: skip
    limits = RiskConstraintsPacket(xs_cap=0.30, min_tier0_weight=0.10, max_yield_stack_weight=0.55, max_active_sleeve_weight=MAX_ACTIVE_SLEEVE_WEIGHT)
    return FundStatePacket(sleeves=rows, constraints=limits)


def test_holding_a_book_that_drifted_over_a_limit_is_no_violation() -> None:
    drifted = {YS: 0.5501, T0: 0.0989, "cex_dex_paper": 0.0505, "xs_funding_vr_paper": 0.3005}
    packet = _packet(drifted)
    assert validate_allocation(hold_weights(packet), packet).valid
    worse = {YS: 0.58, T0: 0.069, "cex_dex_paper": 0.0205, "xs_funding_vr_paper": 0.3305}
    tokens = {v.split(":")[0] for v in validate_allocation(worse, packet).violations}
    assert {"xs_cap_exceeded", "min_tier0_violated", "max_yield_stack_exceeded"} <= tokens


def test_hold_always_carries_the_held_weights() -> None:
    packet = _packet({YS: 0.45, T0: 0.35, "cex_dex_paper": 0.20})
    dec, fallback = _parse_decision({"action": "hold", "target_weights": {YS: 0.30, T0: 0.30, "cex_dex_paper": 0.40}}, packet)
    assert fallback is None
    assert dec.target_weights == hold_weights(packet)


def _solo(weights: dict[str, float], fallback: str | None = None) -> CouncilRunResult:
    return CouncilRunResult(
        strategy_kind="solo", packet_hash="p", fallback_reason=fallback,
        final_decision=DecisionOutput(action="REBALANCE", target_weights=weights),
    )  # fmt: skip


def test_median_ignores_failed_models_and_never_lifts_a_weight() -> None:
    packet = _packet({YS: 0.50, T0: 0.20, "cex_dex_paper": 0.15, "xs_funding_vr_paper": 0.15})
    votes = [
        {YS: 0.55, T0: 0.10, "cex_dex_paper": 0.25, "xs_funding_vr_paper": 0.10},
        {YS: 0.55, T0: 0.10, "cex_dex_paper": 0.10, "xs_funding_vr_paper": 0.25},
        {YS: 0.55, T0: 0.25, "cex_dex_paper": 0.10, "xs_funding_vr_paper": 0.10},
    ]
    res = run_median_blend(packet, [_solo(v) for v in votes])  # the medians add up to 0.85
    assert res.safety_passed and res.final_decision.action == "REBALANCE"
    got = res.final_decision.target_weights
    assert got[YS] == pytest.approx(0.55)
    assert got[T0] == pytest.approx(0.25)
    assert sum(got.values()) == pytest.approx(1.0)

    failed = _solo({YS: 0.0, T0: 1.0}, fallback="provider_error:Timeout")
    again = run_median_blend(packet, [*(_solo(v) for v in votes), failed, failed, failed])
    assert again.final_decision.target_weights == got
    assert run_median_blend(packet, [_solo(votes[0]), failed]).fallback_reason == "insufficient_solo_decisions"
