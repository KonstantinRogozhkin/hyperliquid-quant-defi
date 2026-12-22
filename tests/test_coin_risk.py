"""The fund measures the coins its XS baskets hold now, not only the baskets' past returns."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np
import pytest

from hl_quant.portfolio.coin_risk import (
    COIN_CLOSES,
    UNKNOWN_DAILY_VOL,
    CoinRisk,
    held_symbols,
    load_coin_risk,
    refresh_coin_closes,
)
from hl_quant.autopilot.market_data import fetch_hypercore_daily_closes_with_dates
from hl_quant.autopilot.portfolios.allocators import VolTargetSharpePolicy
from hl_quant.autopilot.portfolios.spec import PortfolioConfigError, build_policy, primary_policy
from hl_quant.autopilot.risk_budget import RESERVE, SAFETY_CEILINGS, AllocationBudget, PaperRiskPolicy, check_paper_book
from hl_quant.common.config_loader import load_yaml_config
from hl_quant.common.io import read_json_safe, write_json_atomic

NOW = int(datetime(2026, 12, 22, 20, tzinfo=timezone.utc).timestamp() * 1000)
VR, CLV = "xs_funding_vr_paper", "xs_clv_pressure_paper"
CONFIG = Path(__file__).resolve().parents[1] / "config" / "portfolios" / "autopilot.yaml"


def _rows(returns: list[float], *, last_day_ago: int = 1) -> list[dict]:
    day = datetime.fromtimestamp(NOW / 1000, tz=timezone.utc).date() - timedelta(days=last_day_ago + len(returns))
    px, out = 100.0, [{"date": str(day), "close": 100.0}]
    for i, r in enumerate(returns, 1):
        px *= 1 + r
        out.append({"date": str(day + timedelta(days=i)), "close": px})
    return out


def _wave(size: float, n: int = 90) -> list[float]:
    return [size if i % 2 else -size for i in range(n)]


def _store(root: Path, **coins: list[dict]) -> None:
    write_json_atomic(root / COIN_CLOSES, {"updated_ms": NOW, "closes": coins})


def test_volatility_takes_the_worse_window_and_unknown_coins_count_as_volatile(tmp_path: Path) -> None:
    calm_month_after_a_storm = _wave(0.10, 60) + _wave(0.01, 30)
    _store(
        tmp_path,
        BTC=_rows(_wave(0.03)),
        ZEC=_rows(calm_month_after_a_storm),
        NEW=_rows(_wave(0.01, 10)),
        OLD=_rows(_wave(0.01), last_day_ago=9),
        LISTED=_rows(_wave(0.05, 40)),
        BROKEN="nope",  # type: ignore[arg-type]
    )
    risk = load_coin_risk(tmp_path, NOW)
    assert risk.daily_vol("BTC") == pytest.approx(0.03)
    assert risk.daily_vol("ZEC") == pytest.approx(np.sqrt((60 * 0.10**2 + 30 * 0.01**2) / 90))
    assert risk.daily_vol("LISTED") == pytest.approx(0.05)
    for coin in ("NEW", "OLD", "BROKEN", "MISSING"):
        assert risk.daily_vol(coin) == UNKNOWN_DAILY_VOL
    assert load_coin_risk(tmp_path / "empty", NOW).daily_vol("BTC") == UNKNOWN_DAILY_VOL


def test_book_volatility_sees_a_hedge_but_gives_unknown_coins_no_credit(tmp_path: Path) -> None:
    _store(tmp_path, BTC=_rows(_wave(0.04)), ETH=_rows(_wave(0.04)))
    risk = load_coin_risk(tmp_path, NOW)
    year = 100 * np.sqrt(365)
    assert risk.book_vol_pct({"BTC": 0.1, "ETH": -0.1}) == pytest.approx(0.0, abs=1e-9)
    assert risk.book_vol_pct({"BTC": 0.1, "ETH": 0.1}) == pytest.approx(0.2 * 0.04 * year)
    assert risk.book_vol_pct({"X": 0.1, "Y": -0.1}) == pytest.approx(0.2 * UNKNOWN_DAILY_VOL * year)
    assert risk.book_vol_pct({}) == 0.0


def _policy(**changes) -> VolTargetSharpePolicy:
    return replace(
        VolTargetSharpePolicy(
            name="t", xs_cap=0.55, active_budget=0.60, max_sleeve_weight=0.30, target_ann_vol_pct=6.0, limit_holdings_vol=True
        ),
        **changes,
    )


def _sleeves() -> dict[str, dict]:
    """Two XS baskets whose past returns are unrelated, and a steady hedged carry."""
    a = [0.004 if i % 2 else -0.003 for i in range(20)]
    b = [0.004 if (i // 2) % 2 else -0.003 for i in range(20)]
    tracks = {VR: a, CLV: b, "cex_dex_paper": [0.0005, 0.0004] * 10}
    return {k: {"active": True, "full_returns": r, "full_returns_dt_hours": [24.0] * 20} for k, r in tracks.items()}


def _allocate(policy: VolTargetSharpePolicy, books: dict, risk: CoinRisk) -> tuple[dict, dict]:
    base = {VR: 0.0, CLV: 0.0, "cex_dex_paper": 0.0, RESERVE: 0.0}
    return policy.allocate(_sleeves(), base, tier0_apr_pct=5.0, xs_exposures=books, coin_risk=risk)


def test_same_coins_in_two_baskets_shrink_them_but_not_the_carry(tmp_path: Path) -> None:
    _store(tmp_path, ZEC=_rows(_wave(0.06)), BTC=_rows(_wave(0.03)))
    risk = load_coin_risk(tmp_path, NOW)
    same = {VR: {"ZEC": -0.6, "BTC": 0.2}, CLV: {"ZEC": -0.6, "BTC": 0.2}}
    opposite = {VR: {"ZEC": -0.6, "BTC": 0.2}, CLV: {"ZEC": 0.6, "BTC": -0.2}}

    old, _ = _allocate(_policy(limit_holdings_vol=False), same, risk)
    hedged, hedged_rec = _allocate(_policy(), opposite, risk)
    stacked, rec = _allocate(_policy(), same, risk)

    assert hedged_rec["holdings_vol"]["scale"] == 1.0
    assert hedged == pytest.approx(old)
    held = rec["holdings_vol"]
    assert held["xs_book_vol_unscaled_pct"] > 6.0 and held["xs_book_vol_pct"] == pytest.approx(6.0)
    assert stacked[VR] == pytest.approx(old[VR] * held["scale"], rel=1e-3)
    assert stacked["cex_dex_paper"] == pytest.approx(old["cex_dex_paper"])
    assert sum(stacked.values()) == pytest.approx(1.0)
    assert stacked[RESERVE] > old[RESERVE]


def test_missing_history_shrinks_the_baskets_instead_of_passing_them(tmp_path: Path) -> None:
    w, rec = _allocate(_policy(), {VR: {"ZEC": -0.6, "BTC": 0.6}, CLV: {}}, load_coin_risk(tmp_path, NOW))
    assert rec["holdings_vol"]["unpriced_coins"] == ["BTC", "ZEC"]
    assert rec["holdings_vol"]["scale"] < 1.0 and w[VR] > 0.0


def test_xs_cap_does_not_make_the_carry_pay_for_risk_nobody_takes() -> None:
    capped, rec = _allocate(_policy(xs_cap=0.10, target_ann_vol_pct=1.2), {}, CoinRisk())
    # The target leaves room under the limit, so a small gain of the baskets does not trigger a trim.
    assert capped[VR] + capped[CLV] == pytest.approx(0.099)
    roomy, _ = _allocate(_policy(xs_cap=0.10, coin_cap_headroom=0.95), {}, CoinRisk())
    assert roomy[VR] + roomy[CLV] == pytest.approx(0.095)
    assert rec["vol_scale"] == 1.0
    loose, loose_rec = _allocate(_policy(xs_cap=0.10, target_ann_vol_pct=1.2, limit_holdings_vol=False), {}, CoinRisk())
    assert loose_rec["vol_scale"] < 1.0 and capped["cex_dex_paper"] > loose["cex_dex_paper"]


def test_coin_risk_cap_tightens_only_volatile_coins(tmp_path: Path) -> None:
    _store(tmp_path, ZEC=_rows(_wave(0.08)), ETH=_rows(_wave(0.04)))
    policy = PaperRiskPolicy(xs_cap=0.55, coin_cap=0.035, coin_cap_headroom=0.95, coin_risk_cap=0.0015)
    budget = AllocationBudget(policy, {VR: {"ZEC": -0.2, "ETH": 0.2}}, "normal", 1, coin_risk=load_coin_risk(tmp_path, NOW))
    assert budget.cap_for("ETH") == pytest.approx(0.035)
    assert budget.cap_for("ZEC") == pytest.approx(0.0015 / 0.08)
    assert budget.cap_for("UNSEEN") == pytest.approx(0.0015 / UNKNOWN_DAILY_VOL)
    # ZEC and ETH weigh the same, so the flat cap alone would let 15% through. The basket is cut whole.
    held = {VR: 0.15, RESERVE: 0.85}
    assert not AllocationBudget(replace(policy, coin_risk_cap=0.0), budget.exposures, "normal", 1).needs_reduction(held)
    assert budget.needs_reduction(held)
    limited = budget.limit(held, held)
    assert limited[VR] * 0.2 == pytest.approx(0.95 * 0.0015 / 0.08)
    assert not budget.needs_reduction(limited)
    # An overlay on top gets only the room this coin has left.
    assert budget.overlay_scale({VR: 0.0}, {VR: 0.15}) == pytest.approx(0.99 * (0.0015 / 0.08) / 0.03)


def test_minute_watch_and_tick_share_the_coin_cap(tmp_path: Path) -> None:
    write_json_atomic(
        tmp_path / f"hl_{VR}" / "state.json",
        {"equity_usd": 50_000, "last_tick_ms": NOW - 1, "positions": {"ZEC": {"qty": -100, "last_mark_px": 100.0, "side": "short"}}},
    )
    write_json_atomic(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "net_equity_usd": 250_000, "gross_equity_usd": 250_000, "last_tick_ms": NOW - 60_000,
            "last_sleeve_equities": {VR: 50_000},
            "sleeve_allocations_usd": {VR: 30_000, RESERVE: 220_000},
            "risk_telemetry": {"loss_budget": {
                "day_utc": NOW // 86_400_000, "opening_net_usd": 250_000, "peak_net_usd": 250_000, "mode": "normal",
            }},
        },
    )
    flat = PaperRiskPolicy(xs_cap=0.55, coin_cap=0.035)
    by_risk = replace(flat, coin_risk_cap=0.0015)
    _store(tmp_path, ZEC=_rows(_wave(0.08)))
    assert check_paper_book(tmp_path, now_ms=NOW, mids={"ZEC": 100.0}, policy=flat) is False
    assert check_paper_book(tmp_path, now_ms=NOW, mids={"ZEC": 100.0}, policy=by_risk) is True
    _store(tmp_path, ZEC=_rows(_wave(0.04)))
    assert check_paper_book(tmp_path, now_ms=NOW, mids={"ZEC": 100.0}, policy=by_risk) is False


def test_closes_are_fetched_once_a_day_and_survive_a_failed_fetch(tmp_path: Path) -> None:
    write_json_atomic(
        tmp_path / f"hl_{VR}" / "state.json",
        {"positions": {"ZEC": {"coin": "ZEC", "qty": -1}, "ETH": {"qty": 2}, "SOL": {"qty": 0}}},
    )
    symbols = held_symbols(tmp_path, [f"hl_{VR}", "hl_missing"])
    assert symbols == ["ZEC", "ETH"]
    asked: list[str] = []
    down = {"on": False}

    def respond(request: httpx.Request) -> httpx.Response:
        import json

        coin = json.loads(request.content)["req"]["coin"]
        asked.append(coin)
        if down["on"]:
            return httpx.Response(400)
        start = NOW - NOW % 86_400_000 - 91 * 86_400_000
        return httpx.Response(200, json=[
            {"t": start + d * 86_400_000, "T": start + (d + 1) * 86_400_000 - 1, "c": str(100 + d % 2)} for d in range(91)
        ])

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        def refresh(now: int, names: list[str] = symbols) -> None:
            refresh_coin_closes(
                tmp_path,
                names,
                lambda coins, days: fetch_hypercore_daily_closes_with_dates(
                    client, coins, lookback_days=days, now_ms=now, info_url="https://example.test/info"
                ),
                now_ms=now,
            )

        midnight = NOW - NOW % 86_400_000
        refresh(NOW)
        assert asked == ["ZEC", "ETH"]
        assert load_coin_risk(tmp_path, NOW).daily_vol("ZEC") < 0.02
        asked.clear()
        refresh(midnight + 86_400_000 - 1)
        assert asked == []  # same UTC day
        down["on"] = True
        stored = read_json_safe(tmp_path / COIN_CLOSES)
        refresh(midnight + 86_400_000 + 60_000)
        assert set(asked) == {"ZEC", "ETH"} and read_json_safe(tmp_path / COIN_CLOSES) == stored
        assert load_coin_risk(tmp_path, midnight + 86_400_000 + 60_000).daily_vol("ZEC") < 0.02


def test_live_fund_must_keep_the_coin_risk_limit_and_stay_under_its_ceiling() -> None:
    doc = load_yaml_config(CONFIG)
    live = primary_policy()
    assert isinstance(live, VolTargetSharpePolicy) and live.limit_holdings_vol and live.needs_coin_risk()
    # One ordinary day at the volatility target stays well inside the day's loss budget.
    assert 1.8 * live.target_ann_vol_pct / 100 / 365**0.5 < live.freeze_loss
    for value, message in ((0.0, "needs coin_risk_cap above 0"), (2 * SAFETY_CEILINGS["coin_risk_cap"], "safety ceiling")):
        bad = {**doc, "limits": {**doc["limits"], "coin_risk_cap": value}}
        with pytest.raises(PortfolioConfigError, match=message):
            build_policy(bad, "test", primary=True)
    params = {**doc["allocator"]["params"], "limit_holdings_vol": 1}
    with pytest.raises(PortfolioConfigError, match="limit_holdings_vol must be true or false"):
        build_policy({**doc, "allocator": {**doc["allocator"], "params": params}}, "test", primary=True)


def test_unset_limits_keep_the_config_epoch_of_other_portfolios() -> None:
    assert "coin_risk_cap" not in PaperRiskPolicy().epoch_fields()
    assert "limit_holdings_vol" not in _policy(limit_holdings_vol=False).epoch_fields()
    assert {"coin_risk_cap", "limit_holdings_vol"} <= set(primary_policy().epoch_fields())
