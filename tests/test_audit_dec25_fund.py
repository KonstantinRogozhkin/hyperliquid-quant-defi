"""Regressions of the 2026-12-25 fund audit: the drawdown brake, volatility cuts, where freed money goes and the journal."""

from __future__ import annotations

import copy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from hl_quant.analytics.desk_payload import build_desk_analytics_payload
from hl_quant.autopilot import fund_checkpoint, market_data, tick as tick_mod, tick_inputs
from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.evidence_allocation import sleeve_evidence, tier0_daily_returns
from hl_quant.autopilot.portfolios.allocators import AiDecisionPolicy, SleeveSelection, StatisticalPolicy
from hl_quant.autopilot.portfolios.spec import primary_policy
from hl_quant.autopilot.portfolios.v3_lab import transfer_costs
from hl_quant.autopilot.rebalance_costs import RebalanceCosts
from hl_quant.autopilot.reserve_guard import ReserveGuard
from hl_quant.autopilot.risk_budget import AllocationBudget, PaperRiskPolicy
from hl_quant.autopilot.sleeve_metrics import collect_desk_sleeve_metrics
from hl_quant.autopilot.trial_inputs import freeze_inputs
from hl_quant.common.io import write_json_atomic
from hl_quant.diagnostics.telemetry._shared import normalize_rebalance_reason
from hl_quant.portfolio.coin_risk import CoinRisk
from hl_quant.portfolio.sleeve_trades import funded_intervals

ROOT = Path(__file__).resolve().parents[1]
MIN_MS = 60_000
HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
T0 = 20_500 * DAY_MS + 8 * HOUR_MS
RESERVE, STACK, CASH = "tier0_lending_reserve", "hyperevm_yield_stack", "uninvested_cash"
SHOCK, VR, CLV = XS_BOOKS = ("xs_funding_shock_paper", "xs_funding_vr_paper", "xs_clv_pressure_paper")
CEX, MICRO = "cex_dex_paper", "micro_alpha_paper"
NAV = 250_000.0
# The live fund's flags that matter here (config/strategies/autopilot.yaml).
CFG = AutopilotConfig(
    min_rebalance_interval_hours=12, rebalance_deadband_pct=5, rebalance_l1_deadband_pct=10,
    max_rebalance_step_weight=0.12, max_yield_stack_weight=0.55, max_single_protocol_yield_stack_weight=0.2,
    min_tier0_reserve_weight=0.05, min_lookthrough_tier0_weight=0.05, max_tier0_reserve_weight=0.08,
    use_sleeve_maker_rebalance_costs=True, sweep_all_idle_cash=True, reserve_to_alpha_cooldown_hours=4,
    reserve_to_alpha_deadband_pct=3, enable_scoped_cap_remediation=True, dust_unwind_full_threshold_weight=0.08,
    target_hlp_reserve_weight=0.0, enable_yield_stack_priority_sweep=True,
)
# These tests are about the other rules of the live policy: every sleeve holds its whole weight, whatever its track proves,
# and all three baskets are allowed. Weight by evidence is tested in test_evidence_weight.py.
_LIVE: Any = primary_policy(ROOT / "config")
POLICY = replace(_LIVE, evidence_full_t=0.0, selection=SleeveSelection(allowed=(*_LIVE.selection.allowed, SHOCK)))
WEIGHTS = {CEX: 0.29, MICRO: 0.10, SHOCK: 0.045, VR: 0.045, CLV: 0.045, STACK: 0.40, RESERVE: 0.075}


def _track(apr: float, vol: float, seed: int, days: int = 30) -> dict[str, Any]:
    n = days * 24
    x = np.random.default_rng(seed).normal(size=n)
    x = (x - x.mean()) / x.std()
    rets = [float(v) for v in apr / 100 / 8760 + vol / 100 / np.sqrt(8760) * x]
    return {"returns": rets, "returns_dt_hours": [1.0] * n, "full_returns": rets, "full_returns_dt_hours": [1.0] * n,
            "full_returns_end_ms": [float(T0 - (n - 1 - i) * HOUR_MS) for i in range(n)]}  # fmt: skip


def _sleeve(apr: float, vol: float, seed: int, **kw: Any) -> dict[str, Any]:
    return {"active": True, "equity_usd": 100_000.0, "starting_capital_usd": 100_000.0, "positions_count": 5,
            "deployed_frac": 0.4, "leverage": 1.2, "days_tracked": 30, "elapsed_days": 30.0, "reserve_apr_pct": 6.0,
            "swept_share": 0.5, **_track(apr, vol, seed), **kw}  # fmt: skip


def _sleeves(**dd: float) -> dict[str, dict[str, Any]]:
    """A calm book: XS baskets expected to earn far more than Tier-0, so selling them never pays back."""
    out = {
        RESERVE: {"active": True, "apr_pct": 6.0, "yield_stack_healthy": True, "yield_stack_apr_pct": 14.0,
                  "yield_stack_protocol_aprs": {"axis": 14.0, "tori": 13.0, "liminal": 12.0}},
        CEX: _sleeve(14, 4, 1, apr_pct=14.0),
        MICRO: _sleeve(8, 4, 2),
        **{name: _sleeve(30, 10, 5 + i) for i, name in enumerate(XS_BOOKS)},
    }  # fmt: skip
    for name, pct in dd.items():
        out[name]["trailing_dd_pct"] = pct
    return out


class Fund:
    """The live policy (or another one) ticking on hand-made sleeves in a scratch directory."""

    def __init__(
        self, root: Path, weights: dict[str, float], *, last_rebalance_h: float = 20.0, policy: Any = None, **state: Any
    ) -> None:
        self.root = root
        self.policy = policy or POLICY
        self.write_books()
        write_json_atomic(root / "hl_autopilot/state.json", {
            "starting_capital_usd": NAV, "gross_equity_usd": NAV, "net_equity_usd": NAV, "pre_perf_net_equity_usd": NAV,
            "hwm_net_share_price": 1.0, "last_tick_ms": T0 - HOUR_MS,
            "last_rebalance_ms": T0 - int(last_rebalance_h * HOUR_MS),
            "sleeve_allocations_usd": {k: NAV * w for k, w in weights.items()}, "actual_weights": weights,
            "target_weights": weights, "cta_state": {"weights": {}, "last_closes": {}}, "sleeve_trade_ms": {},
            "last_sleeve_equities": {k: 100_000.0 for k in weights if k not in (RESERVE, STACK, CASH)}, **state,
        })  # fmt: skip

    def write_books(self, leg: float = 0.01, ts_ms: int = T0) -> None:
        for i, name in enumerate(XS_BOOKS):
            legs = {f"C{i}{j}": {"coin": f"C{i}{j}", "signed_notional_usd": (1 if j % 2 else -1) * 100_000.0 * leg} for j in range(10)}
            write_json_atomic(self.root / f"hl_{name}/state.json", {"equity_usd": 100_000.0, "last_tick_ms": ts_ms - MIN_MS, "positions": legs})

    def tick(self, hour: float, sleeves: dict[str, dict[str, Any]], *, cfg: AutopilotConfig = CFG, closes: Any = None) -> dict[str, Any]:
        market = {"closes": closes or {"BTC": [100.0] * 75}, "mids": {"BTC": 100.0}, "funding": {}, "btc_dvol": 50.0}
        return tick_mod.run_autopilot_tick(
            data_root=self.root, cfg=cfg, now_ms=T0 + int(hour * HOUR_MS), risk_policy=self.policy,
            market_snapshot=copy.deepcopy(market), sleeve_snapshot=sleeves, durable=False,
        )["state"]

    def halt(self) -> None:
        write_json_atomic(self.root / "circuit_breaker.json", {
            "tripped": True, "severity": "halted", "manual_ack_required": True, "reasons": [{"code": "manual_halt"}],
            "evaluated_at_ms": T0, "tripped_at_ms": T0 - HOUR_MS, "cooldown_until_ms": 0,
        })  # fmt: skip

    @property
    def journal(self) -> pd.DataFrame:
        return pd.read_parquet(self.root / "hl_autopilot/rebalances.parquet")


@pytest.fixture(autouse=True)
def healthy_reserve(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tick_mod, "reserve_guard", lambda _root, now_ms: ReserveGuard("ok", now_ms, 0.0))


def _settled(root: Path, **kw: Any) -> tuple[Fund, dict[str, Any]]:
    """The fund after its own model has placed every sleeve, with the cooldown over."""
    probe = Fund(root / "probe", WEIGHTS)
    for hour in range(8):
        target = probe.tick(hour, _sleeves())["target_weights"]
    fund = Fund(root / "fund", target, **kw)
    return fund, target


# --------------------------------------------------------------------------- allocator-1: the drawdown brake


def test_drawdown_brake_halves_the_weight_the_allocator_gave(tmp_path: Path) -> None:
    fund, target = _settled(tmp_path)
    assert 0.03 < target[SHOCK] < 0.10  # far below the 30% ceiling the brake used to halve
    st = fund.tick(0, _sleeves(**{SHOCK: 7.0}))
    assert st["target_weights"][SHOCK] == pytest.approx(target[SHOCK] / 2, abs=2e-3)
    assert st["actual_weights"][SHOCK] == pytest.approx(target[SHOCK] / 2, abs=2e-3)
    assert st["risk_telemetry"]["dd_brake_actions"] == {SHOCK: "halve(7.00%>=6.0%)"}
    assert st["risk_telemetry"]["rebalance_reason"] == "drawdown_brake"
    # What the brake took waits in Tier-0; nothing else is traded and the plan's clock stays where it was.
    for other in (VR, CLV, CEX, MICRO, STACK):
        assert st["actual_weights"][other] == pytest.approx(target[other], abs=2e-3), other
    assert st["actual_weights"][RESERVE] == pytest.approx(target[RESERVE] + target[SHOCK] / 2, abs=3e-3)
    assert st["last_rebalance_ms"] == T0 - 20 * HOUR_MS


@pytest.mark.parametrize(("dd", "share"), [(5.9, 1.0), (6.0, 0.5), (11.9, 0.5), (12.0, 0.0)])
def test_brake_steps_are_those_of_the_guide(tmp_path: Path, dd: float, share: float) -> None:
    fund, target = _settled(tmp_path)
    st = fund.tick(0, _sleeves(**{SHOCK: dd}))
    assert st["target_weights"][SHOCK] == pytest.approx(target[SHOCK] * share, abs=2e-3)
    assert st["actual_weights"][SHOCK] == pytest.approx(target[SHOCK] * share, abs=2e-3)


def test_drawdown_hovering_at_the_step_trades_once(tmp_path: Path) -> None:
    fund, target = _settled(tmp_path)
    traded = []
    for hour in range(24):
        st = fund.tick(hour, _sleeves(**{SHOCK: 6.1 if hour % 2 == 0 else 5.9}))
        if st["risk_telemetry"]["rebalanced_this_tick"]:
            traded.append(hour)
    assert traded == [0]
    assert st["actual_weights"][SHOCK] == pytest.approx(target[SHOCK] / 2, abs=3e-3)


def test_brake_is_reported_only_for_a_weight_it_cut(tmp_path: Path) -> None:
    fund, _ = _settled(tmp_path)
    sleeves = _sleeves(**{SHOCK: 7.0}) | {"hip3_paper": _sleeve(2, 8, 11, trailing_dd_pct=9.0)}
    actions = fund.tick(0, sleeves)["risk_telemetry"]["dd_brake_actions"]
    assert set(actions) == {SHOCK}  # HIP-3 has no weight in the fund, so nothing of it was halved


def test_ai_weights_do_not_fade_while_a_sleeve_is_in_drawdown(tmp_path: Path) -> None:
    held = {CEX: 0.20, SHOCK: 0.08, STACK: 0.40, RESERVE: 0.32}
    policy = AiDecisionPolicy(portfolio_id="x", selection=SleeveSelection(allowed=(CEX, SHOCK)), xs_cap=0.3, override_config_caps=True)
    fund = Fund(tmp_path, held, policy=policy)
    for hour in range(4):  # no decision on disk: the arm holds what it has
        st = fund.tick(hour, _sleeves(**{SHOCK: 3.0}), cfg=replace(CFG, sleeve_dd_warn_pct=2.0, sleeve_dd_stop_pct=4.0))
    assert st["target_weights"][SHOCK] == pytest.approx(0.08, abs=2e-3)
    assert st["risk_telemetry"]["dd_brake_actions"] == {}


# --------------------------------------------------------------------------- allocator-3: the volatility target


def test_held_baskets_are_cut_back_to_the_volatility_target(tmp_path: Path) -> None:
    fund, target = _settled(tmp_path)
    held = sum(target[k] for k in XS_BOOKS)
    fund.write_books(leg=0.05)  # the same coins at five times the size: the book now swings far beyond 4% a year
    trades = [fund.tick(hour, _sleeves())["risk_telemetry"]["rebalanced_this_tick"] for hour in range(11)]
    st = fund.tick(11, _sleeves())
    record = st["risk_telemetry"]["evidence_allocation"]["holdings_vol"]
    wanted = sum(st["target_weights"][k] for k in XS_BOOKS)
    now = sum(st["actual_weights"][k] for k in XS_BOOKS)
    assert record["scale"] < 0.6 and wanted < 0.65 * held
    assert now <= wanted * 1.1 + 2e-3
    # The targets are smoothed, so the cut takes a few ticks. Then it is over.
    assert set(fund.journal["reason"]) == {"volatility_target"}
    assert trades[0] and not any(trades[6:])
    assert st["actual_weights"][CEX] == pytest.approx(target[CEX], abs=3e-3)
    assert st["actual_weights"][STACK] == pytest.approx(target[STACK], abs=3e-3)


def test_small_volatility_overshoot_is_left_alone(tmp_path: Path) -> None:
    fund, target = _settled(tmp_path)
    vol = fund.tick(0, _sleeves())["risk_telemetry"]["evidence_allocation"]["holdings_vol"]["xs_book_vol_pct"]
    fund.write_books(leg=0.01 * 1.05 * 4.0 / vol)  # 5% over the target
    st = fund.tick(1, _sleeves())
    assert st["risk_telemetry"]["evidence_allocation"]["holdings_vol"]["scale"] == pytest.approx(1 / 1.05, abs=0.02)
    assert st["risk_telemetry"]["rebalanced_this_tick"] is False


# --------------------------------------------------------------------------- allocator-2, booking-2, booking-3


def test_stopped_sleeve_goes_to_tier0_not_above_the_stack_target(tmp_path: Path) -> None:
    fund, target = _settled(tmp_path)
    st = fund.tick(0, _sleeves(**{SHOCK: 12.5}))
    assert st["actual_weights"][SHOCK] == 0.0
    assert st["actual_weights"][STACK] == pytest.approx(target[STACK], abs=1e-3)
    assert st["actual_weights"][RESERVE] == pytest.approx(target[RESERVE] + target[SHOCK], abs=3e-3)
    assert st["risk_telemetry"]["tick_rebalance_cost_usd"] < 5.0  # no 15 bps entry into the stack


def test_halted_fund_does_not_buy_the_yield_stack(tmp_path: Path) -> None:
    _, target = _settled(tmp_path)
    weights = {**target, STACK: target[STACK] - 0.08, MICRO: target[MICRO] + 0.03, RESERVE: target[RESERVE] + 0.05}
    halted = Fund(tmp_path / "halted", weights, target_weights=target)
    halted.halt()
    st = halted.tick(0, _sleeves())
    assert st["risk_telemetry"]["emergency_breach_triggers"] == ["circuit_breaker_derisk"]
    assert st["actual_weights"][MICRO] < weights[MICRO] - 0.02  # the cut itself still runs
    assert st["actual_weights"][STACK] == pytest.approx(weights[STACK], abs=1e-3)


def test_sweep_of_idle_cash_is_new_money_for_a_weak_issuer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, target = _settled(tmp_path)
    weights = {**target, STACK: target[STACK] - 0.06, CASH: 0.06}
    swept = Fund(tmp_path / "swept", weights, last_rebalance_h=1.0, target_weights=target)
    seen: list[tuple[float, float]] = []
    real = fund_checkpoint.without_new_money

    def spy(fractions: Any, _no_buy: Any, *, before_usd: float, after_usd: float) -> dict[str, float]:
        seen.append((before_usd, after_usd))
        return real(fractions, {"axis"}, before_usd=before_usd, after_usd=after_usd)

    monkeypatch.setattr(fund_checkpoint, "without_new_money", spy)
    st = swept.tick(0, _sleeves())
    assert st["risk_telemetry"]["rebalance_reason"] == "zero_target_tail_sweep"
    before, after = seen[0]
    assert after - before == pytest.approx(0.06 * NAV, rel=0.02)
    assert sum(st["yield_stack_held_mix"].values()) < 0.97  # the weak issuer's share of the new money stays out
    # The swept purchase is remembered, so the next plan does not sell it within hours.
    assert st["sleeve_trade_ms"][STACK] == {"buy": T0}


def test_sweep_does_not_lift_the_stack_above_its_target(tmp_path: Path) -> None:
    _, target = _settled(tmp_path)
    weights = {**target, RESERVE: target[RESERVE] - 0.05, CASH: 0.05}
    st = Fund(tmp_path / "swept", weights, last_rebalance_h=1.0).tick(0, _sleeves())
    assert st["risk_telemetry"]["rebalance_reason"] == "zero_target_tail_sweep"
    assert st["actual_weights"][STACK] == pytest.approx(target[STACK], abs=1e-3)
    assert st["actual_weights"][RESERVE] == pytest.approx(target[RESERVE], abs=1e-3)


# --------------------------------------------------------------------------- prod-decisions-1: smoothing


def test_departed_sleeve_leaves_its_weight_in_tier0(tmp_path: Path) -> None:
    _, target = _settled(tmp_path)
    xs = sum(target[k] for k in XS_BOOKS)
    weights = {**target, **dict.fromkeys(XS_BOOKS, 0.0), CASH: xs}  # the baskets were sold while the reserve was shut
    st = Fund(tmp_path / "cash", weights).tick(0, _sleeves())
    for name in (CEX, MICRO, STACK):
        assert st["target_weights"][name] <= target[name] + 2e-3, name
    assert sum(st["target_weights"].values()) == pytest.approx(1.0, abs=1e-3)


# --------------------------------------------------------------------------- allocator-5: Tier-0 at the rate of its day


def _falling_rate(days: int = 30) -> dict[str, float]:
    first = datetime.fromtimestamp((T0 - days * DAY_MS) / 1000, tz=timezone.utc)
    return {(first + timedelta(days=i)).strftime("%Y-%m-%d"): 7.2 if i < days - 2 else 5.3 for i in range(days + 1)}


def _idle(rates: dict[str, float]) -> dict[str, Any]:
    """A sleeve that has not traded for a month and earned what Tier-0 paid on each day."""
    info = _sleeve(0, 0.0, 3, equity_usd=101_000.0)
    dates = [datetime.fromtimestamp(ms / 1000 - 1, tz=timezone.utc).strftime("%Y-%m-%d") for ms in info["full_returns_end_ms"]]
    rets = [rates[d] / 100 / 8760 * (1 + 1e-3 * (-1) ** i) for i, d in enumerate(dates)]
    return {**info, "returns": rets, "full_returns": rets}


def test_idle_sleeve_has_no_excess_over_the_rate_of_its_own_days() -> None:
    rates = _falling_rate()
    sleeves = {
        RESERVE: {"active": True, "apr_pct": 5.3, "apr_by_day": rates}, MICRO: _idle(rates),
        CEX: _sleeve(16, 1.5, 1), VR: _sleeve(25, 20, 6),
    }  # fmt: skip
    policy = StatisticalPolicy(active_budget=0.40, max_sleeve_weight=0.20, selection=SleeveSelection(allowed=(CEX, MICRO, VR)))
    weights, _ = policy.allocate(sleeves, {k: 0.1 for k in sleeves}, tier0_apr_pct=5.3)
    assert weights[MICRO] < 0.02 and weights[VR] > 0.15
    live: Any = primary_policy(ROOT / "config")
    proven_sleeves = {
        **sleeves,
        MICRO: {**sleeves[MICRO], "closed_trades_count": 100, "sharpe_ex_outliers": 1.0},
    }
    with_history, _ = live.allocate(copy.deepcopy(proven_sleeves), {k: 0.1 for k in proven_sleeves}, tier0_apr_pct=5.3)
    del proven_sleeves[RESERVE]["apr_by_day"]
    without, _ = live.allocate(copy.deepcopy(proven_sleeves), {k: 0.1 for k in proven_sleeves}, tier0_apr_pct=5.3)
    assert with_history[MICRO] < without[MICRO]
    assert abs(sleeve_evidence(_idle(rates), tier0_apr_pct=5.3, tier0_by_day=rates)["excess_apr_pct"]) < 0.15
    assert sleeve_evidence(_idle(rates), tier0_apr_pct=5.3)["excess_apr_pct"] > 1.5


def test_tier0_rate_of_a_day_without_a_record() -> None:
    known = {"2026-12-05": 7.3, "2026-12-08": 3.65}
    paid = tier0_daily_returns(["2026-12-01", "2026-12-05", "2026-12-06", "2026-12-09"], known, tier0_apr_pct=1.0)
    assert paid == pytest.approx([2e-4, 2e-4, 2e-4, 1e-4])
    assert tier0_daily_returns(["2026-12-01"], {}, tier0_apr_pct=3.65) == pytest.approx([1e-4])


def test_rate_history_reaches_the_live_fund_and_the_frozen_portfolios(tmp_path: Path) -> None:
    day = datetime.fromtimestamp(T0 / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    path = tmp_path / "live/hl_autopilot/ticks.parquet"
    path.parent.mkdir(parents=True)
    pd.DataFrame({"tick_ms": [T0 - 60 * DAY_MS, T0, T0 + HOUR_MS], "tier0_lending_apr_pct": [None, 6.0, 7.0]}).to_parquet(path)
    assert collect_desk_sleeve_metrics(tmp_path / "live")[RESERVE]["apr_by_day"] == {day: 6.5}
    freeze_inputs(tmp_path / "live", tmp_path / "frozen", {})
    assert collect_desk_sleeve_metrics(tmp_path / "frozen")[RESERVE]["apr_by_day"] == {day: 6.5}


# --------------------------------------------------------------------------- booking-4 and the cost of the CTA's capital

FALLING = {"BTC": [100.0 * 0.99**i for i in range(75)], "ETH": [50.0 * 0.985**i for i in range(75)]}


def test_unfunded_cta_pays_nothing_and_adds_no_history(tmp_path: Path) -> None:
    fund = Fund(tmp_path, WEIGHTS)
    for hour in range(3):
        st = fund.tick(hour, _sleeves(), closes=FALLING)
        assert st["sleeve_allocations_usd"].get("crisis_cta", 0.0) == 0.0
        assert st["risk_telemetry"]["cta_net_ret_pct"] == 0.0
    assert not st["cta_state"].get("return_history")


def test_changing_the_ctas_capital_costs_its_share_of_the_book() -> None:
    costs = RebalanceCosts(CFG, {}, 100_000.0, cta_bps=1.5 * 1.2)
    enter = costs.cta_flow_cost_usd({"crisis_cta": 0.10}, {}, 100_000.0)
    assert enter == pytest.approx(10_000 * 1.2 * 1.5 / 1e4)
    assert costs.cta_flow_cost_usd({"crisis_cta": 0.0}, {"crisis_cta": 0.10}, 100_000.0) == pytest.approx(enter)
    assert costs.cta_flow_cost_usd({"crisis_cta": 0.10}, {"crisis_cta": 0.10}, 100_000.0) == 0.0


def test_selling_the_cta_is_charged_to_the_fund(tmp_path: Path) -> None:
    cta = {"weights": {"BTC": -0.5, "ETH": -0.5}, "last_closes": {"BTC": 100.0, "ETH": FALLING["ETH"][-1]}}
    _, target = _settled(tmp_path)
    fund = Fund(tmp_path / "cta", {**target, "crisis_cta": 0.05, RESERVE: target[RESERVE] - 0.05}, last_rebalance_h=1.0, cta_state=cta)
    st = fund.tick(0, _sleeves(), closes=FALLING)
    assert st["risk_telemetry"]["emergency_breach_triggers"] == ["cta_cap"]  # only the excess over 2% NAV is sold
    sold = (0.05 - st["actual_weights"]["crisis_cta"]) * NAV
    book = sum(abs(w) for w in st["cta_state"]["weights"].values())
    assert sold > 0.02 * NAV and book > 0.1
    assert st["risk_telemetry"]["tick_rebalance_cost_usd"] == pytest.approx(sold * book * CFG.cta_turnover_cost_bps / 1e4, rel=0.05)


def test_plan_that_sells_the_cta_counts_its_legs_in_the_estimate(tmp_path: Path) -> None:
    _, target = _settled(tmp_path)
    cta = {"weights": {"BTC": -0.5, "ETH": -0.5}, "last_closes": {"BTC": 100.0, "ETH": FALLING["ETH"][-1]}}
    weights = {**target, "crisis_cta": 0.015, RESERVE: target[RESERVE] - 0.015}  # under its 2% limit, so nothing is urgent
    bought = {"crisis_cta": {"buy": T0 - HOUR_MS}}  # too fresh to be swept as a leftover: the plan is only quoted

    def estimate(bps: float) -> tuple[float, dict[str, Any]]:
        fund = Fund(tmp_path / f"cta{bps}", weights, last_rebalance_h=1.0, cta_state=cta, sleeve_trade_ms=bought)
        st = fund.tick(0, _sleeves(), cfg=replace(CFG, cta_turnover_cost_bps=bps), closes=FALLING)
        return st["risk_telemetry"]["est_rebalance_cost_usd"], st

    (free, _), (paid, st) = estimate(0.0), estimate(10.0)
    sold = (0.015 - st["target_weights"]["crisis_cta"]) * NAV
    book = sum(abs(w) for w in st["cta_state"]["weights"].values())
    assert sold > 0.005 * NAV and book > 0.1
    assert paid - free == pytest.approx(sold * book * 10.0 / 1e4, rel=0.05)


def test_curve_of_an_unfunded_cta_is_flat_in_old_ticks_too(tmp_path: Path) -> None:
    store = tmp_path / "hl_autopilot"
    ticks = [T0 + i * DAY_MS for i in range(6)]
    store.mkdir()
    pd.DataFrame({"tick_ms": ticks, "equity_usd": 1.0, "net_equity_usd": 1.0, "cta_net_ret_pct": [0.0, 2.0, 1.0, -3.0, -3.0, -3.0]}).to_parquet(store / "ticks.parquet")
    journal = pd.DataFrame({
        "tick_ms": [ticks[0], ticks[2]],
        "before_weights_json": [json.dumps({}), json.dumps({"crisis_cta": 0.05})],
        "after_weights_json": [json.dumps({"crisis_cta": 0.05}), json.dumps({"crisis_cta": 0.0})],
    })  # fmt: skip
    journal.to_parquet(store / "rebalances.parquet")
    assert funded_intervals(ticks, journal, "crisis_cta") == [False, True, True, False, False, False]
    assert funded_intervals(ticks, None, "crisis_cta") == [True] * 6
    write_json_atomic(store / "state.json", {"equity_usd": 1.0, "last_tick_ms": ticks[-1], "cta_state": {"cum_pnl_usd": 5.0, "weights": {}}})
    row = next(r for r in build_desk_analytics_payload(tmp_path)["leaderboard"] if r["id"] == "crisis_cta")
    assert row["max_dd_net_pct"] == 0.0


def test_savings_do_not_count_the_ctas_side_of_a_crossing() -> None:
    cfg = AutopilotConfig(use_sleeve_maker_rebalance_costs=False, rebalance_cost_bps=2.5)
    book = {"deployed_frac": 1.0, "leverage": 1.0}
    costs = RebalanceCosts(cfg, {"a": book, "b": book}, 100_000.0)
    doc = {
        "gross_flow_notional_usd": 40_000.0, "netted_offset_usd": 20_000.0, "gross_fee_savings_usd": 5.0,
        "participating_sleeves": ["a", "b", "crisis_cta"],
        "per_coin": [{"coin": "BTC", "sleeves": {"a": 10_000.0, "crisis_cta": -10_000.0}}, {"coin": "ETH", "sleeves": {"b": 20_000.0}}],
    }  # fmt: skip
    tgt = {"a": 0.1, "b": 0.2}
    naive = costs.trading_cost_usd(tgt, {}, 100_000.0)
    assert naive == pytest.approx(7.5)
    assert costs.netting_savings(naive_cost_usd=naive, tgt_w=tgt, act_w={}, netting_doc=doc) == pytest.approx(2.5)


# --------------------------------------------------------------------------- the journal: booking-5, prod-decisions-3, prod-ui-8


def test_cut_by_a_coin_limit_names_the_coin_and_is_no_regime_shift(tmp_path: Path) -> None:
    fund, target = _settled(tmp_path)
    legs = {"BIG": {"coin": "BIG", "signed_notional_usd": 60_000.0}, "OTHER": {"coin": "OTHER", "signed_notional_usd": -60_000.0}}
    write_json_atomic(fund.root / f"hl_{VR}/state.json", {"equity_usd": 100_000.0, "last_tick_ms": T0 - MIN_MS, "positions": legs})
    st = fund.tick(0, _sleeves())
    row = fund.journal.iloc[-1]
    assert row["reason"] == row["trigger_reason"] == "paper_risk_budget"
    assert (row["risk_limit"], row["risk_coin"]) in {("coin_cap", "BIG"), ("coin_cap", "OTHER")}
    assert row["risk_value_pct"] > row["risk_limit_pct"] == pytest.approx(100 * 0.0015 / 0.08, rel=0.01)
    assert st["actual_weights"][VR] < target[VR] - 0.01
    assert not st.get("last_regime_shift_ms")


def test_broken_limit_is_the_one_that_sells() -> None:
    policy = PaperRiskPolicy(xs_cap=0.20, cta_cap=0.02, coin_cap=0.03, net_delta_cap=0.03)
    legs = {SHOCK: {"BTC": 0.2}, VR: {"ETH": -0.2}}

    def broken(held: dict[str, float], mode: str = "normal") -> tuple[Any, Any]:
        budget = AllocationBudget(policy, legs, mode, 1.0, False, CoinRisk())
        out = budget.broken_limit(held)
        assert bool(out["risk_limit"]) == budget.needs_reduction(held)
        return out["risk_limit"], out["risk_coin"]

    assert broken({SHOCK: 0.05, VR: 0.05}) == (None, None)
    assert broken({"crisis_cta": 0.03}) == ("cta_cap", None)
    assert broken({SHOCK: 0.11, VR: 0.11}) == ("xs_cap", None)
    assert broken({SHOCK: 0.16, VR: 0.03}) == ("coin_cap", "BTC")
    assert broken({SHOCK: 0.01}, "defensive") == ("loss_budget", None)
    # A sleeve the policy closes is sold whatever its size, and a limit that is switched off (0) is never the reason.
    policy = replace(policy, net_delta_cap=0.0)
    assert broken({"stat_arb_paper": 0.10, SHOCK: 0.05}) == ("closed_sleeve", None)
    assert broken({SHOCK: 0.05}) == (None, None)


def test_idle_reserve_put_to_work_has_its_own_reason(tmp_path: Path) -> None:
    _, target = _settled(tmp_path)
    weights = {**target, CEX: target[CEX] - 0.035, RESERVE: target[RESERVE] + 0.035}
    fund = Fund(tmp_path / "idle", weights, target_weights=target)
    st = fund.tick(0, _sleeves())
    assert st["risk_telemetry"]["rebalance_deadband_pct"] == 3.0
    assert fund.journal.iloc[-1]["reason"].startswith("reserve_to_alpha_drift(3.")


def test_risk_cuts_count_as_protective_costs() -> None:
    # The state counts these cuts as cap breaches; the diagnostics page must not count them again under another name.
    assert {normalize_rebalance_reason(r) for r in ("drawdown_brake", "volatility_target", "evidence_weight", "sleeve_removed")} == {"cap_breach"}
    ticks = pd.DataFrame({"tick_ms": [T0, T0 + HOUR_MS], "config_hash": "a", "rebalance_cost_usd": [1.0, 2.0], "overlay_rebal_cost_usd": 0.0})
    rows = pd.DataFrame({"tick_ms": [T0, T0 + HOUR_MS], "reason": ["drawdown_brake", "deadband_drift(6.00%)"], "trigger_reason": ["paper_risk_budget", "drift_band_breach"]})
    spent = transfer_costs(ticks, rows, T0 + HOUR_MS)["1"]["physical_by_reason_usd"]
    assert spent["protective"] == 1.0 and spent["drift"] == 2.0


# --------------------------------------------------------------------------- losses beyond a sleeve's money


@pytest.mark.parametrize("reserve_usd", [20_000.0, 500.0])
def test_overlay_loss_is_booked_once_and_in_full(tmp_path: Path, reserve_usd: float) -> None:
    rest = NAV - 10_000.0 - reserve_usd
    weights = {MICRO: 10_000.0 / NAV, CEX: rest / NAV, RESERVE: reserve_usd / NAV}
    policy = PaperRiskPolicy(portable_alpha_overlay_cap=0.10)
    fund = Fund(tmp_path, weights, policy=policy, portable_alpha_overlay_usd={MICRO: 5_000.0})
    crashed = _sleeves() | {MICRO: _sleeve(8, 4, 2, equity_usd=20_000.0)}
    cfg = replace(CFG, max_tick_nav_jump_pct=0.0, enable_yield_bearing_margin_collateral=False)
    st = fund.tick(0, crashed, cfg=cfg)
    pnl = {s["name"]: s["tick_pnl_usd"] for s in st["sleeves"]}
    moved = st["gross_equity_usd"] + st["risk_telemetry"]["tick_rebalance_cost_usd"] - NAV
    assert moved == pytest.approx(-12_000.0, abs=30.0)  # 80% of $15 000, whoever pays for it
    assert sum(pnl.values()) == pytest.approx(moved, abs=1.0)
    assert pnl[MICRO] == pytest.approx(-10_000.0, abs=1.0)


# --------------------------------------------------------------------------- prod-marks-6, gap-outage-recovery-2


def test_funding_of_every_perp_comes_from_the_funds_tick(tmp_path: Path) -> None:
    write_json_atomic(tmp_path / "hl_spot_perp_paper/snapshot.json", {"opportunities": [{"base_symbol": "BTC", "funding_apr_pct": 11.0}]})
    write_json_atomic(tmp_path / "hl_autopilot/tick_snapshot.json", {"market": {"funding": {"BTC": 9.0, "ONDO": -37.5, "KPEPE": -10.9}}})
    rates = market_data._load_local_funding_apr_map(tmp_path)
    assert rates == {"BTC": 11.0, "ONDO": -37.5, "KPEPE": -10.9}


def test_slow_candles_do_not_hold_up_the_prices(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    asked: list[tuple[str, float]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        asked.append((body["type"], clock[0]))
        if body["type"] == "candleSnapshot":
            clock[0] += 25.0  # hangs until the client gives up
            return httpx.Response(503)
        return httpx.Response(200, json={"BTC": "50000"} if body["type"] == "allMids" else [{"universe": []}, []])

    yesterday = (datetime.fromtimestamp(T0 / 1000, tz=timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")
    write_json_atomic(tmp_path / "hl_benchmarks/daily_closes.json", {"benchmarks": {
        "BTC": [{"date": yesterday, "close": 49_000.0}], "ETH": [{"date": "2025-01-01", "close": 3_000.0}],
    }})  # fmt: skip
    with httpx.Client(transport=httpx.MockTransport(answer)) as client:
        market = tick_inputs._load_tick_market(
            client, cfg=replace(CFG, enable_cta_regime_gate=False), data_root=tmp_path, info_url="https://x/info",
            daily_closes=None, market_snapshot=None, obs_utc="", ts_ms=T0, state={}, risk_policy=None, watch_marks={},
            sleeves={}, btc_dvol=None,
        )
    assert next(at for kind, at in asked if kind == "allMids") == 0.0
    assert clock[0] < 90.0  # the job has 180 s
    assert market.live_marks == {"BTC": 50_000.0}
    assert market.closes_map == {"BTC": [49_000.0]}  # the stored days stand in, unless they are weeks old
