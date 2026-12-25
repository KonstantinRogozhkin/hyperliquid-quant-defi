"""An XS basket the fund holds keeps a jumpy coin within the fund's limit, so the fund need not sell all three."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from hl_quant import hl_xs_meta_combiner as combiner
from hl_quant import hl_xsec_alpha_paper as xsec
from hl_quant.apps.xsec.fund_limits import FUND_STATE_MAX_AGE_MS, LEG_LIMIT_BAND, fund_leg_limits
from hl_quant.autopilot.portfolios import spec
from hl_quant.autopilot.risk_budget import RESERVE, XS, AllocationBudget
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.portfolio.coin_risk import COIN_CLOSES, load_coin_risk
from tests.test_hl_xsec_alpha_paper import _make_synthetic_market

H = 3_600_000
T0 = 1_798_156_800_000  # 2026-12-25 00:00 UTC
SHOCK, VR, CLV = "xs_funding_shock_paper", "xs_funding_vr_paper", "xs_clv_pressure_paper"
CFG = replace(combiner._build_sleeve_configs(None)[SHOCK], weight_ema_alpha=1.0, idle_cash_lending_apr_pct=6.0)
POLICY = spec.primary_policy()
JUMPY = "ZEC"
CALM_VOL, JUMPY_VOL = 0.04, 0.206  # STRK on December 24: 20.6% a day
SHOCKS = {"SOL": 0.0005, "HYPE": 0.0003, "SUI": -0.0004, JUMPY: -0.0006, "NEAR": -0.0002}


def _closes(vol: float) -> list[dict[str, Any]]:
    day, px, rows = datetime.fromtimestamp(T0 / 1000, tz=timezone.utc).date(), 100.0, []
    for i in range(95, 0, -1):
        px *= 1 + (vol if i % 2 else -vol)
        rows.append({"date": str(day - timedelta(days=i)), "close": px})
    return rows


def _market(**moves: float) -> tuple[Any, Any, Any]:
    ctxs, candles, funding = _make_synthetic_market(now_ms=T0, n_hours=200, funding_shock_last_8h=SHOCKS)
    return {c: {**x, "mark_px": x["mark_px"] * moves.get(c, 1.0)} for c, x in ctxs.items()}, candles, funding


def _fund(root: Path, *, now_ms: int = T0, share: float = 0.06, vols: dict[str, float] | None = None) -> None:
    coins = _market()[0]
    closes = {c: _closes((vols or {JUMPY: JUMPY_VOL}).get(c, CALM_VOL)) for c in coins}
    write_json_atomic(root / COIN_CLOSES, {"updated_ms": now_ms, "closes": closes})
    write_json_atomic(
        root / "hl_autopilot" / "state.json",
        {
            "last_tick_ms": now_ms - H // 2,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "sleeve_allocations_usd": {name: share * 250_000.0 for name in (SHOCK, VR, CLV)},
        },
    )


def _tick(root: Path, market: tuple[Any, Any, Any], now_ms: int = T0, folder: str = f"hl_{SHOCK}") -> dict[str, Any]:
    ctxs, candles, funding = market
    return xsec.run_xsec_alpha_paper_tick(
        state_dir=root / folder, cfg=CFG, now_ms=now_ms, live_ctxs=ctxs, candles_by_coin=candles, funding_by_coin=funding
    )


def _legs(result: dict[str, Any]) -> dict[str, float]:
    """Signed legs as shares of the basket's equity."""
    equity = float(result["state"]["equity_usd"])
    return {c: float(p["signed_notional_usd"]) / equity for c, p in result["state"]["positions"].items()}


def _fund_budget(root: Path, books: dict[str, dict[str, float]]) -> AllocationBudget:
    return AllocationBudget(POLICY, books, "normal", 1.0, coin_risk=load_coin_risk(root, T0))


def _held(share: float) -> dict[str, float]:
    return {SHOCK: share, VR: share, CLV: share, RESERVE: 1.0 - 3 * share}


def test_a_jumpy_coin_is_opened_within_the_fund_limit_and_no_basket_is_cut(tmp_path: Path) -> None:
    free = _legs(_tick(tmp_path / "free", _market()))
    root = tmp_path / "held"
    _fund(root)
    ticked = _tick(root, _market())
    limited = _legs(ticked)
    limit = fund_leg_limits(root / f"hl_{SHOCK}", SHOCK, [JUMPY], T0)[JUMPY]
    assert ticked["state"]["last_signal_meta"]["fund_coin_limits"] == {JUMPY: pytest.approx(limit, abs=1e-4)}
    assert limit == pytest.approx(0.95 * 0.0015 / JUMPY_VOL / 0.20, rel=0.02)
    assert abs(free[JUMPY]) > 2 * limit  # the basket alone would hold 7-12%
    assert abs(limited[JUMPY]) <= limit * (1 + 1e-6)

    # The other legs stay, and the basket is still neutral.
    assert set(limited) == set(free)
    assert abs(sum(limited.values())) <= 0.0075 + 1e-6
    # Three such baskets at the fund's whole XS budget: cut as they were, left alone now.
    share = POLICY.xs_cap * POLICY.coin_cap_headroom / 3
    assert _fund_budget(root, {b: free for b in (SHOCK, VR, CLV)}).needs_reduction(_held(share))
    assert not _fund_budget(root, {b: {JUMPY: limited[JUMPY]} for b in (SHOCK, VR, CLV)}).needs_reduction(_held(share))


def test_the_december_24_cut_does_not_happen_with_limited_legs(tmp_path: Path) -> None:
    """Weights and STRK legs of the fund at 23:06 UTC: the fund sold 36% of all three baskets."""
    _fund(tmp_path)
    weights = {SHOCK: 0.0566, VR: 0.0770, CLV: 0.0460, RESERVE: 0.8204}
    legs = {SHOCK: 0.070, VR: 0.093, CLV: -0.005}
    cut = _fund_budget(tmp_path, {b: {JUMPY: leg} for b, leg in legs.items()}).limit(weights, weights)
    assert cut[VR] / weights[VR] == pytest.approx(0.636, abs=0.01)
    limits = {b: fund_leg_limits(tmp_path / f"hl_{b}", b, [JUMPY], T0)[JUMPY] for b in legs}
    capped = {b: {JUMPY: max(-limits[b], min(limits[b], leg))} for b, leg in legs.items()}
    assert not _fund_budget(tmp_path, capped).needs_reduction(weights)


def test_any_split_of_the_xs_budget_keeps_limited_legs_within_the_fund_limit(tmp_path: Path) -> None:
    _fund(tmp_path)
    leg = fund_leg_limits(tmp_path / f"hl_{VR}", VR, [JUMPY], T0)[JUMPY]
    budget = _fund_budget(tmp_path, {b: {JUMPY: leg} for b in XS})
    for a, b in ((1.0, 0.0), (0.0, 1.0), (0.5, 0.5), (0.2, 0.1)):
        w = {SHOCK: a * POLICY.xs_cap, VR: b * POLICY.xs_cap, CLV: (1 - a - b) * POLICY.xs_cap, RESERVE: 1 - POLICY.xs_cap}
        assert not budget.needs_reduction(w)


@pytest.mark.parametrize("case", ["no_state", "no_money", "old_state", "broken_config", "research_copy"])
def test_a_basket_outside_the_fund_trades_as_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    free = _tick(tmp_path / "free", _market())["state"]["positions"]
    root, folder = tmp_path / "root", f"hl_{SHOCK}"
    if case != "no_state":
        _fund(root, share=0.0 if case == "no_money" else 0.06)
    if case == "old_state":
        path = root / "hl_autopilot" / "state.json"
        write_json_atomic(path, {**read_json_safe(path), "last_tick_ms": T0 - FUND_STATE_MAX_AGE_MS - 1})  # type: ignore[dict-item]
    if case == "broken_config":
        def broken() -> None:
            raise spec.PortfolioConfigError("autopilot.yaml: broken")

        monkeypatch.setattr(spec, "primary_policy", broken)
    if case == "research_copy":
        folder = f"xs_rebalance_shadow__{SHOCK}__baseline"
    assert _tick(root, _market(), folder=folder)["state"]["positions"] == free


def test_coins_of_ordinary_volatility_are_left_alone(tmp_path: Path) -> None:
    free = _tick(tmp_path / "free", _market())["state"]["positions"]
    _fund(tmp_path / "held", vols={JUMPY: CALM_VOL})
    assert _tick(tmp_path / "held", _market())["state"]["positions"] == free


def test_a_lost_price_history_does_not_trade_the_basket(tmp_path: Path) -> None:
    free = _tick(tmp_path / "free", _market())["state"]["positions"]
    root = tmp_path / "held"
    _fund(root)
    (root / COIN_CLOSES).unlink()
    assert _tick(root, _market())["state"]["positions"] == free


def test_a_held_leg_is_cut_back_once_it_outgrows_its_limit(tmp_path: Path) -> None:
    """The coin became jumpy after the basket bought it; noise inside the band is not traded."""
    root = tmp_path / "root"
    before = _legs(_tick(root, _market()))
    _fund(root, now_ms=T0 + H)
    after = _tick(root, _market(), T0 + H)
    legs, limit = _legs(after), 0.95 * 0.0015 / JUMPY_VOL / 0.20
    assert abs(before[JUMPY]) > 2 * limit
    assert abs(legs[JUMPY]) <= limit * (1 + LEG_LIMIT_BAND)
    assert abs(sum(legs.values())) <= 0.0075 + 1e-6 and set(legs) == set(before)
    assert abs(after["state"]["post_fill_neutrality"]["exposures"]["btc_beta"]) <= 0.05

    inside = 1 + LEG_LIMIT_BAND / 2
    _fund(root, now_ms=T0 + 2 * H)
    calm = _tick(root, _market(**{JUMPY: inside}), T0 + 2 * H)
    assert not [t for t in calm["trades"] if t["coin"] == JUMPY]


@pytest.mark.parametrize("case", ["breaker", "lost_candles"])
def test_an_oversized_leg_waits_out_a_halt_and_a_data_gap(tmp_path: Path, case: str) -> None:
    root = tmp_path / "root"
    before = _legs(_tick(root, _market()))
    _fund(root, now_ms=T0 + H)
    market = _market()
    if case == "breaker":
        doc = {"tripped": True, "severity": "halted", "reasons": [{"code": "h6_critical_stress"}], "evaluated_at_ms": T0 + H}
        write_json_atomic(root / "circuit_breaker.json", doc)
    else:
        market[1][JUMPY] = []
    after = _legs(_tick(root, market, T0 + H))
    assert after[JUMPY] == pytest.approx(before[JUMPY], rel=1e-3)


def test_the_fund_limit_still_cuts_a_basket_that_broke_its_own(tmp_path: Path) -> None:
    _fund(tmp_path)
    budget = _fund_budget(tmp_path, {SHOCK: {JUMPY: 0.10}, VR: {JUMPY: 0.10}, CLV: {JUMPY: 0.10}})
    held = _held(0.06)
    assert budget.needs_reduction(held)
    assert sum(budget.limit(held, held)[b] for b in (SHOCK, VR, CLV)) * 0.10 <= 0.0015 / JUMPY_VOL + 1e-9
