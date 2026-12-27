"""Regression tests for the 25 December audit: spot_perp, cross_dex, cex_dex and their public feeds."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest
from typer.testing import CliRunner

from hl_quant import cex_perp_public as cpp
from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_cex_dex_paper as cdx
from hl_quant import hl_cross_dex_paper as xdp
from hl_quant import hl_spot_perp_arb as spa
from hl_quant import hl_stat_arb_paper as sap
from hl_quant.alpha.carry.spot_perp import sizing
from hl_quant.apps.carry_entry import record_signed_spread
from hl_quant.apps.cex_dex.context import PairTick
from hl_quant.apps.cex_dex.valuation import awaits_settlement
from hl_quant.diagnostics.telemetry.trade_extraction import _extract_strategy_trades
from hl_quant.scheduling.commands import build_carry_sleeve_cmd
from tests.test_audit_dec24_carry import H, M, WED, _deep, _hip3_cfg, _hip3_tick, _mkt, _q
from tests.test_audit_dec24_payback import _reserve_inputs
from tests.test_cex_dex_margin_tiers import _close_reasons

DAY = 24 * H


# --------------------------------------------------------------------------- spot_perp helpers


def _prod_cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sleeve: str = "spot_perp_paper") -> Any:
    """The config of the scheduled command, built by its own CLI."""
    name = {"spot_perp_paper": "spot_perp", "cross_dex_paper": "cross_dex", "cex_dex_paper": "cex_dex"}[sleeve]
    cli = __import__(f"scripts.analytics.run_hl_{name}_paper_tick", fromlist=["app"])
    module, runner = (cli.spa, "run_spot_perp_paper_tick") if name == "spot_perp" else (cli.cdp, f"run_{name}_paper_tick")
    seen: dict[str, Any] = {}

    def fake_tick(_client: Any, **kw: Any) -> dict[str, Any]:
        seen.update(kw)
        return {"status": "duplicate_hour_skipped", "tick": {"ts_ms": 0}, "state": {}}

    with monkeypatch.context() as patch:
        patch.setattr(module, runner, fake_tick)
        argv = build_carry_sleeve_cmd(sleeve, tmp_path, tmp_path)[2:]
        res = CliRunner().invoke(cli.app, argv)
        assert res.exit_code == 0, res.output
    return seen["cfg"]


def _market(base: str, token: str, pair: str, *, px: float = 100.0, apr: float = 10.95, max_lev: int = 25) -> dict[str, Any]:
    return {
        "base_symbol": base, "spot_pair": pair, "spot_token": token, "quote_token": "USDC", "is_proxy_hedge": False,
        "spot_mid_px": px, "perp_mark_px": px * 1.0002, "perp_oracle_px": px, "funding_rate_h": apr / 876_000.0,
        "spot_day_vol_usd": 3e7, "perp_day_vol_usd": 1e9, "perp_oi_usd": 1e9, "only_isolated": False, "max_leverage": max_lev,
        "expected_half_life_hours": 720.0,
    }  # fmt: skip


def _spot_tick(root: Path, cfg: Any, ts: int, markets: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
    px = {m["spot_pair"]: m["spot_mid_px"] for m in markets} | {m["base_symbol"]: m["perp_mark_px"] for m in markets}

    def book(coin: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        p = px[coin]
        return [(p * (1 - 2e-5 * i), 1e7 / p) for i in range(1, 6)], [(p * (1 + 2e-5 * i), 1e7 / p) for i in range(1, 6)]

    return spa.run_spot_perp_paper_tick(
        None, state_dir=root / "hl_spot_perp_paper", cfg=cfg, now_ms=ts, markets=markets, book_fetcher=book,
        hlp_summary=(7.96, 1.4e8), data_root=root, use_live_borrow_rates=False, **kw,
    )  # fmt: skip


def _held(base: str, token: str, pair: str, *, own_margin: float, ntl: float = 8_000.0, max_lev: int = 10, **kw: Any) -> dict[str, Any]:
    """A pair as the book of 25 December holds it: portfolio margin with 85% of the spot leg as collateral."""
    return {
        "base_symbol": base, "spot_pair": pair, "spot_token": token, "asset_tier": spa.classify_asset_tier(base), "rate_mode": "floating",
        "boros_locked_apr_pct": None, "boros_maturity_ms": None, "boros_margin_usd": 0.0, "qty": ntl / 100.0, "entry_spot_px": 100.0,
        "entry_perp_px": 100.02, "last_spot_px": 100.0, "last_perp_px": 100.02, "spot_notional_usd": ntl, "spot_collateral_usd": ntl,
        "perp_notional_usd": ntl * 1.0002, "perp_margin_usd": own_margin, "portfolio_margin": True, "pm_collateral_haircut": 0.15,
        "pm_collateral_credit_usd": 0.85 * ntl, "perp_liq_distance_pct": 80.0, "effective_perp_leverage": 1.1, "max_leverage": max_lev,
        "direction": "forward", "opened_ms": WED - 5 * DAY, "last_accrual_ms": WED - 30 * M, "hours_held": 120.0, "entry_funding_apr_pct": 12.0,
        "live_funding_apr_pct": 10.95, "cum_funding_usd": 12.0, "cum_cost_usd": 6.0, "entry_cost_usd": 6.0, "payback_achieved": True, **kw,
    }  # fmt: skip


def _spot_state(root: Path, positions: dict[str, dict[str, Any]], *, equity: float = 100_000.0, ewma: float = 10.95, **kw: Any) -> None:
    locked = sum(p["spot_collateral_usd"] + p["perp_margin_usd"] + p["boros_margin_usd"] for p in positions.values())
    rec = {b: {"val": ewma, "last_ms": WED - 30 * M, "samples": 200} for b in positions}
    state = {
        "starting_capital_usd": 100_000.0, "equity_usd": equity, "free_cash_usd": 0.0, "swept_treasury_usd": equity - locked,
        "positions": positions, "last_tick_ms": WED - 30 * M, "ewma_24h_apr_by_symbol": rec, "ewma_exit_apr_by_symbol": rec, **kw,
    }  # fmt: skip
    path = root / "hl_spot_perp_paper" / "state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state), encoding="utf-8")


# --------------------------------------------------------------------------- spot_perp: what the spot leg earns


def test_plain_hype_and_bridged_eth_earn_no_staking_yield(tmp_path: Path) -> None:
    """Prod inputs of 25 December: kHYPE pays 1.89%, stHYPE 1.85%, WBETH 2.09%; plain HYPE and UETH pay nothing."""
    (tmp_path / "hl_hyperevm_yield_stack").mkdir()
    (tmp_path / "hl_hyperevm_yield_stack/snapshot.json").write_text(json.dumps({"inputs": {"khype_apy_pct": 1.89, "sthype_apy_pct": 1.85}}))
    (tmp_path / "hl_forward_paper").mkdir()
    (tmp_path / "hl_forward_paper/lst_yields_cache.json").write_text(json.dumps({"apy": {"ETH": 0.020914, "SOL": 0.046319}}))
    cfg = spa.SpotPerpPaperConfig(enable_yield_bearing_collateral=True, default_ueth_collateral_apr_pct=0.0, default_ubtc_collateral_apr_pct=0.0)
    inputs = spa._load_yield_benchmarks(tmp_path, cfg)[2]

    def apr(base: str, token: str, rates: dict[str, Any] = inputs) -> float:
        return sizing._resolve_spot_collateral_apr_pct(base, token, rates, cfg)

    assert [apr("HYPE", "HYPE"), apr("ETH", "UETH"), apr("SOL", "USOL"), apr("BTC", "UBTC")] == [0.0] * 4
    assert [apr("HYPE", "KHYPE"), apr("HYPE", "STHYPE")] == [1.89, 1.85]  # the live rate, without a 2.5% floor under it
    assert apr("HYPE", "KHYPE", {}) == cfg.default_lst_collateral_apr_pct
    assert sizing.loop_collateral_token("HYPE", khype_loop=True) == "KHYPE"  # the loop mints its HYPE into kHYPE


def test_hype_below_the_hurdle_is_not_opened_on_an_invented_yield(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The hurdle of plain HYPE is about 8.8% here; 2.5% of imaginary staking let it in at 6.3%."""
    _reserve_inputs(tmp_path, observed_ms=WED - H, peg_bps=3.0, peg_ms=WED)
    cfg = _prod_cfg(tmp_path, monkeypatch)
    for i in range(3):
        state = _spot_tick(tmp_path, cfg, WED + i * H, [_market("HYPE", "HYPE", "@107", apr=8.4)])["state"]
    assert state["positions"] == {}
    assert state["recent_gate_rejections"][-1]["reason"] == "roe_hurdle"


# --------------------------------------------------------------------------- spot_perp: portfolio margin


@pytest.mark.parametrize(("base", "token", "accepted"), [("HYPE", "HYPE", 0.65), ("BTC", "UBTC", 0.50), ("ZEC", "UZEC", None), ("SOL", "USOL", None)])
def test_portfolio_margin_takes_only_the_collateral_hyperliquid_takes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, base: str, token: str, accepted: float | None
) -> None:
    cfg = _prod_cfg(tmp_path, monkeypatch)
    assert cfg.enable_portfolio_margin
    for i in range(3):
        state = _spot_tick(tmp_path, cfg, WED + i * H, [_market(base, token, "@1", apr=40.0)])["state"]
    pos = state["positions"][base]
    assert pos["portfolio_margin"] is (accepted is not None)
    assert pos["pm_collateral_credit_usd"] == pytest.approx((accepted or 0.0) * pos["spot_notional_usd"], rel=1e-3)
    if accepted is None:  # the short stands on its own cash, far enough from the exchange's liquidation
        maintenance = 0.5 / pos["max_leverage"]
        own_distance = (pos["perp_margin_usd"] / pos["perp_notional_usd"] - maintenance) / (1.0 + maintenance) * 100.0
        assert pos["perp_liq_distance_pct"] == pytest.approx(own_distance, abs=0.1) and own_distance >= 18.0


def test_open_pairs_move_to_their_own_margin_without_a_close(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ZEC on prod: $378 of own margin under a $400 maintenance requirement, shown as 80% away from liquidation."""
    cfg = _prod_cfg(tmp_path, monkeypatch)
    pairs = {"ZEC": _held("ZEC", "UZEC", "@272", own_margin=378.0), "HYPE": _held("HYPE", "HYPE", "@107", own_margin=640.0)}
    _spot_state(tmp_path, pairs)
    markets = [_market("ZEC", "UZEC", "@272", max_lev=10), _market("HYPE", "HYPE", "@107", max_lev=10)]
    res = _spot_tick(tmp_path, cfg, WED, markets, exit_only=True)
    zec, hype = res["state"]["positions"]["ZEC"], res["state"]["positions"]["HYPE"]
    assert [(t["action"], t["base_symbol"], t["reason"]) for t in res["trades_this_tick"]] == [("MARGIN_TOPUP", "ZEC", "spot_is_not_pm_collateral")]
    assert zec["portfolio_margin"] is False and zec["perp_margin_usd"] == pytest.approx(8_001.6 / 1.5, rel=1e-3)
    assert zec["perp_liq_distance_pct"] == pytest.approx((1 / 1.5 - 0.05) / 1.05 * 100, abs=0.1)
    assert hype["portfolio_margin"] is True and hype["perp_margin_usd"] == pytest.approx(640.0, abs=1.0)
    assert hype["pm_collateral_haircut"] == 0.35  # was 0.15
    assert res["state"]["equity_usd"] == pytest.approx(100_000.0, abs=5.0)  # the margin moved, no money was lost
    # It happens once: the next tick finds an ordinary pair.
    again = _spot_tick(tmp_path, cfg, WED + 30 * M, markets)
    assert again["trades_this_tick"] == [] and set(again["state"]["positions"]) == {"ZEC", "HYPE"}


def test_own_margin_comes_from_the_idle_hlp_reserve_when_cash_runs_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The book parks idle cash in HLP: a pair is not liquidated for the lack of money that lies there."""
    cfg = _prod_cfg(tmp_path, monkeypatch)
    _spot_state(tmp_path, {"ZEC": _held("ZEC", "UZEC", "@272", own_margin=378.0)}, equity=20_000.0, hlp_reserve_usd=11_600.0, swept_treasury_usd=22.0)
    res = _spot_tick(tmp_path, cfg, WED, [_market("ZEC", "UZEC", "@272", max_lev=10)], exit_only=True)
    zec = res["state"]["positions"]["ZEC"]
    assert [t["action"] for t in res["trades_this_tick"]] == ["MARGIN_TOPUP"]
    assert zec["perp_margin_usd"] == pytest.approx(8_001.6 / 1.5, rel=1e-3)
    assert res["state"]["equity_usd"] == pytest.approx(20_000.0, abs=3.0)


def test_a_short_without_cash_for_its_own_margin_is_still_liquidated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _prod_cfg(tmp_path, monkeypatch)
    _spot_state(tmp_path, {"ZEC": _held("ZEC", "UZEC", "@272", own_margin=378.0)}, equity=8_378.0)
    res = _spot_tick(tmp_path, cfg, WED, [_market("ZEC", "UZEC", "@272", max_lev=10)], exit_only=True)
    assert [t["reason"] for t in res["trades_this_tick"] if t["action"] == "CLOSE"] == ["perp_margin_liquidation"]


# --------------------------------------------------------------------------- spot_perp: Boros lock


def _boros(bid: float, days: float = 35.0) -> dict[str, dict[str, Any]]:
    return {"BTC": {"fixed_bid_apr_pct": bid, "maturity_ms": WED + int(days * DAY), "days_to_maturity": days}}


@pytest.mark.parametrize(
    ("ewma", "live", "bid", "locked"),
    [
        (10.9, 2.07, 7.78, False),  # 24 December on prod: one low reading inside an hour of a 10.9% day
        (2.0, 10.95, 7.78, False),  # a rate that has just come back is no reason either
        (2.0, 2.07, 7.78, False),  # beats the floating rate, but 6% on capital with the Boros margin is no more than the reserve pays
        (2.0, 2.07, 10.0, True),
    ],
)
def test_boros_lock_beats_the_day_and_the_reserve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ewma: float, live: float, bid: float, locked: bool
) -> None:
    _reserve_inputs(tmp_path, observed_ms=WED - H, peg_bps=3.0, peg_ms=WED)  # the reserve pays 5.91%
    cfg = _prod_cfg(tmp_path, monkeypatch)
    _spot_state(tmp_path, {"BTC": _held("BTC", "UBTC", "@142", own_margin=800.0, max_lev=40)}, ewma=ewma)
    res = _spot_tick(tmp_path, cfg, WED, [_market("BTC", "UBTC", "@142", apr=live, max_lev=40)], boros_rates=_boros(bid), exit_only=True)
    pos = res["state"]["positions"]["BTC"]
    assert (pos["rate_mode"] == "boros_fixed") is locked
    assert [t["action"] for t in res["trades_this_tick"]] == (["BOROS_LOCK"] if locked else [])


def test_boros_lock_is_shown_with_its_own_rate_and_margin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _prod_cfg(tmp_path, monkeypatch)
    lock = {"rate_mode": "boros_fixed", "boros_locked_apr_pct": 6.74, "boros_margin_usd": 800.0, "margin_locked_usd": 800.0}
    held = _held("BTC", "UBTC", "@142", own_margin=800.0, max_lev=40, boros_maturity_ms=WED + 30 * DAY, **lock)
    _spot_state(tmp_path, {"BTC": held})
    market = [_market("BTC", "UBTC", "@142", max_lev=40)]
    pos = _spot_tick(tmp_path, cfg, WED, market, boros_rates={}, exit_only=True)["state"]["positions"]["BTC"]
    assert pos["live_locked_roe_apr_pct"] == pytest.approx(6.74 * 8_001.6 / (8_000.0 + 800.0 + 800.0), abs=0.02)  # was 9.9 of the floating rate
    assert pos["timeline_snapshots"][-1]["fixed_yu_apr"] == 6.74

    row = next(t for rows in _extract_strategy_trades(tmp_path, "spot_perp_paper") for t in rows if t["status"] == "open")
    assert row["avg_realized_spread_apr"] == 6.74 and row["live_health"]["current_spread_spot_apr"] == 6.74
    assert row["capital_efficiency"]["total_locked_capital_usd"] == pytest.approx(9_600.0, abs=2.0)

    # Matured: the margin comes back and the journal says so.
    res = _spot_tick(tmp_path, cfg, WED + 31 * DAY, market, boros_rates={}, exit_only=True)
    assert [t["action"] for t in res["trades_this_tick"]] == ["BOROS_UNLOCK"]
    assert res["state"]["positions"]["BTC"]["boros_margin_usd"] == 0.0


def test_boros_fee_is_not_charged_twice_in_the_decision() -> None:
    """The coupon is net of the 10 bps fee; the same fee and a 9 bps perp round trip used to raise the hurdle again."""
    from hl_quant.apps.spot_perp.boros_lock import quote_boros_lock

    cfg = spa.SpotPerpPaperConfig(use_dynamic_boros_ttm_hurdle=True)
    bid = {"fixed_bid_apr_pct": 14.0, "maturity_ms": WED + 14 * DAY}
    args: dict[str, Any] = {"perp_notional_usd": 8e3, "locked_capital_usd": 9e3, "collateral_apr_pct": 0.0, "tier0_apr_pct": 5.0, "cfg": cfg, "now_ms": WED}
    coupon = 14.0 - 0.1 * 365 / 14
    room = coupon / 1.1 - (2.0 * math.sqrt(0.5) + 0.75 * math.sqrt(0.5))
    lock = quote_boros_lock(bid, live_apr_pct=room - 0.05, ewma_24h_apr_pct=1.0, **args)
    assert lock is not None and lock.apr_pct == round(coupon, 2)
    assert quote_boros_lock(bid, live_apr_pct=room + 0.05, ewma_24h_apr_pct=1.0, **args) is None


# --------------------------------------------------------------------------- spot_perp: market data


def _spot_meta(pairs: list[tuple[str, str, float, float]]) -> httpx.Client:
    """HyperCore answers for ``(pair, token, price, volume)`` next to a PUMP and an ETH perp at 100."""
    tokens = [{"index": 0, "name": "USDC"}, *({"index": i, "name": t} for i, (_, t, _, _) in enumerate(pairs, 1))]
    spot = [
        {"tokens": tokens, "universe": [{"name": p, "tokens": [i, 0]} for i, (p, *_) in enumerate(pairs, 1)]},
        [{"coin": p, "midPx": str(px), "dayNtlVlm": str(vol)} for p, _, px, vol in pairs],
    ]
    ctx = {"markPx": "100", "oraclePx": "100", "funding": "0.0000125", "dayNtlVlm": "1e9", "openInterest": "1e6"}
    perps = [{"universe": [{"name": c, "maxLeverage": 10} for c in ("PUMP", "ETH", "SOL")]}, [ctx] * 3]

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=perps if json.loads(req.content)["type"] == "metaAndAssetCtxs" else spot)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_held_pair_is_priced_by_its_own_pair_only() -> None:
    """The PUMP memecoin (@20) out-trades UPUMP (@188) for a day: the held UPUMP leg must not be marked at 3% of its price."""
    client = _spot_meta([("@188", "UPUMP", 100.0, 6e4), ("@20", "PUMP", 3.0, 9e4)])
    rows = spa.fetch_matched_spot_perp_markets(client, include_bases={"PUMP": "@188"})
    assert [(r["spot_pair"], r["spot_mid_px"]) for r in rows] == [("@188", 100.0)]
    gone = _spot_meta([("@20", "PUMP", 3.0, 9e4)])
    assert spa.fetch_matched_spot_perp_markets(gone, include_bases={"PUMP": "@188"}) == []


def test_staked_tokens_are_not_matched_one_to_one_with_the_perp() -> None:
    """WBETH is worth 1.11 ETH and BNSOL 1.15 SOL: hedged token for token a tenth of the leg stays open."""
    client = _spot_meta([("@900", "WBETH", 109.0, 1e6), ("@901", "BNSOL", 109.0, 1e6), ("@151", "UETH", 100.0, 1e6)])
    assert [r["spot_token"] for r in spa.fetch_matched_spot_perp_markets(client)] == ["UETH"]


def test_a_stale_liquidation_map_marks_no_squeeze() -> None:
    doc = {"observed_at_ms": WED - 8 * H, "clusters": [{"coin": "BTC", "mark_px": 100.0, "nearest_short_liq_px": 110.0}]}
    assert spa._extract_upside_squeeze_coins(doc, now_ms=WED) == {"BTC"}
    assert spa._extract_upside_squeeze_coins(doc, now_ms=WED + 30 * DAY) == set()


# --------------------------------------------------------------------------- cross_dex: GRVT units, Lighter outage


def _grvt(interval_h: int, rate: str) -> cds.DexMarketQuote:
    """HYPE (4h) and an 8h contract as GRVT answered on 25 December 2026."""
    ticker = {"mark_price": "100", "funding_rate_8h_curr": rate, "funding_rate": rate, "next_funding_time": str((WED + H) * 1_000_000)}
    inst = {"instrument": "HYPE_USDT_Perp", "base": "HYPE", "quote": "USDT", "kind": "PERPETUAL", "funding_interval_hours": interval_h}

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"result": [inst] if req.url.path.endswith("/all_instruments") else ticker})

    cds._GRVT_INST_CACHE.clear()
    return cds.fetch_grvt_quotes(httpx.Client(transport=httpx.MockTransport(handler)))["HYPE"]


def test_grvt_rate_belongs_to_the_interval_of_the_contract() -> None:
    assert [_grvt(4, "0.005").funding_apr_pct, _grvt(8, "0.01").funding_apr_pct] == pytest.approx([10.95, 10.95])


def test_grvt_4h_coupon_is_charged_in_full(tmp_path: Path) -> None:
    """A $1,750 short on GRVT that pays 0.005% per 4 hours owes $0.0875 at the settlement; half of it was booked."""
    quote = _grvt(4, "-0.005")
    settle = quote.next_funding_ms
    assert settle is not None
    pos = {
        "coin": "HYPE", "other_dex": "grvt", "hl_sign": 1.0, "leg_notional_usd": 1_750.0, "entry_hl_px": 100.0, "entry_other_px": 100.0,
        "last_hl_px": 100.0, "last_other_px": 100.0, "hl_qty": 17.5, "other_qty": 17.5, "opened_ms": WED - 2 * H, "last_accrual_ms": settle - 10 * M,
        "last_other_funding_rate_h": quote.funding_rate_h, "other_next_funding_ms": settle, "other_funding_interval_hours": 4.0,
    }  # fmt: skip
    (tmp_path / "state.json").write_text(json.dumps({"equity_usd": 5e4, "last_tick_ms": settle - 10 * M, "positions": {"HYPE": pos}}))
    state = xdp.run_cross_dex_paper_tick(
        None, state_dir=tmp_path, cfg=xdp.CrossDexPaperConfig(idle_cash_lending_apr_pct=0.0, min_tick_interval_ms=600_000), now_ms=settle + 5 * M,
        hl_quotes={"HYPE": _q("hyperliquid", 0.0, coin="HYPE")}, lighter_quotes={}, grvt_quotes={"HYPE": quote}, exit_only=True,
    )["state"]
    assert state["positions"]["HYPE"]["cum_other_funding_usd"] == pytest.approx(-0.0875, abs=1e-4)


def test_lighter_outage_does_not_stop_the_exits_of_other_venues(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def down(_client: Any) -> dict[str, Any]:
        raise httpx.HTTPStatusError("503", request=httpx.Request("GET", "https://l"), response=httpx.Response(503))

    monkeypatch.setattr(cds, "fetch_lighter_quotes", down)
    pos = {
        "coin": "SOL", "other_dex": "aster", "hl_sign": -1.0, "leg_notional_usd": 1_750.0, "entry_hl_px": 100.0, "entry_other_px": 100.0,
        "last_hl_px": 100.0, "last_other_px": 100.0, "hl_qty": 17.5, "other_qty": 17.5, "opened_ms": WED - 60 * H, "hours_held": 60.0,
        "direction": "Short HL / Long aster",
    }  # fmt: skip
    lighter = {**pos, "coin": "ZEC", "other_dex": "lighter"}
    state = {"equity_usd": 5e4, "last_tick_ms": WED - 30 * M, "positions": {"SOL": pos, "ZEC": lighter}}
    (tmp_path / "state.json").write_text(json.dumps(state))
    hl = {"SOL": _q("hyperliquid", -900.0), "ZEC": _q("hyperliquid", -900.0, coin="ZEC")}
    res = xdp.run_cross_dex_paper_tick(
        httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(503))), state_dir=tmp_path, now_ms=WED, exit_only=True,
        cfg=xdp.CrossDexPaperConfig(idle_cash_lending_apr_pct=0.0, enable_extended=False, enable_variational=False, enable_grvt=False),
        hl_quotes=hl, aster_quotes={"SOL": _q("aster", 0.0, raw="SOLUSDT")}, book_fetcher=lambda *_: _deep(),
    )  # fmt: skip
    assert [t["coin"] for t in res["trades"] if t["action"] == "CLOSE"] == ["SOL"]
    assert set(res["state"]["positions"]) == {"ZEC"}  # no quote of its own venue: held as it is


def test_the_scan_looks_at_the_venues_of_the_book(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two of three refusals of the book were on Aster, GRVT and Variational, and the scan read dYdX and Paradex instead."""
    from scripts.analytics import run_cross_dex_arb_scan as scan

    cfg = _prod_cfg(tmp_path, monkeypatch, "cross_dex_paper")
    optional = ("extended", "dydx", "paradex", "aster", "variational", "grvt")
    asked: list[str] = []

    def fetcher(venue: str) -> Any:
        return lambda *_a, **_kw: asked.append(venue) or {"SOL": _q(venue, 0.0)}

    monkeypatch.setattr(cds, "fetch_hyperliquid_quotes", lambda _c: {"SOL": _q("hyperliquid", 40.0)})
    for venue in ("lighter", *optional):
        monkeypatch.setattr(cds, f"fetch_{venue}_quotes", fetcher(venue))
    res = CliRunner().invoke(scan.app, ["--no-l2-depth", "--output-dir", str(tmp_path / "scan")])
    assert res.exit_code == 0, res.output
    book = {"lighter", *(v for v in optional if getattr(cfg, f"enable_{v}"))}
    assert set(asked) == set(pd.read_parquet(tmp_path / "scan/opportunities.parquet")["other_dex"]) == book


# --------------------------------------------------------------------------- the EWMAs of a spread


def _pair_ewma(root: Path, step_ms: int, steps: int) -> float:
    """EWMA of a cex_dex pair whose spread fell from 100% to 0, marked every ``step_ms``."""
    pos = {
        "coin": "SOL", "cex_venue": "bybit", "cex_raw_symbol": "SOLUSDT", "short_hl": True, "hl_sign": -1.0, "cex_px_currency": "usdc",
        "leg_notional_usd": 3_000.0, "hl_notional_usd": 3_000.0, "cex_notional_usd": 3_000.0, "hl_margin_usd": 1_000.0, "cex_margin_usd": 1_000.0,
        "margin_locked_usd": 2_000.0, "last_hl_px": 100.0, "last_cex_px": 100.0, "ewma_spread_apr_pct": 100.0, "live_spread_apr_pct": 100.0,
        "opened_ms": WED - H, "last_accrual_ms": WED, "hours_held": 1.0,
    }  # fmt: skip
    root.mkdir()
    (root / "state.json").write_text(json.dumps({"equity_usd": 1e5, "last_tick_ms": WED, "positions": {"SOL": pos}}))
    cfg = cdx.CexDexPaperConfig(idle_cash_lending_apr_pct=0.0, min_tick_interval_ms=600_000, exit_ewma_half_life_hours=24.0)
    for i in range(1, steps + 1):
        state = cdx.run_cex_dex_paper_tick(
            state_dir=root, cfg=cfg, now_ms=WED + i * step_ms, hl_quotes={"SOL": _q("hyperliquid", 0.0)}, book_fetcher=lambda *_: _deep(),
            cex_quotes_by_venue={"bybit": {"SOL": _q("bybit", 0.0, raw="SOLUSDT", funding_interval_h=8.0)}},
        )["state"]
    return float(state["positions"]["SOL"]["ewma_spread_apr_pct"])


def test_held_spread_ewma_keeps_its_half_life_at_any_cadence(tmp_path: Path) -> None:
    """24 hours were 3.4 at four ticks an hour: a floor of 5% per tick replaced the weight of the elapsed time."""
    by_quarter = _pair_ewma(tmp_path / "a", 15 * M, 8)
    assert by_quarter == pytest.approx(_pair_ewma(tmp_path / "b", 30 * M, 4), abs=0.01)
    assert by_quarter == pytest.approx(100.0 * 0.5 ** (2 / 24), abs=0.01)


@pytest.mark.parametrize("book", ["cross_dex", "hip3"])
def test_every_carry_book_decays_the_held_spread_by_time(tmp_path: Path, book: str) -> None:
    """A pair opened at 60% whose spread is gone: two hours later 94% of it are left, not 81%."""
    kw: dict[str, Any] = {"exit_ewma_half_life_hours": 24.0}
    for i in range(5):
        apr = 60.0 if i == 0 else 0.0
        if book == "hip3":
            state = _hip3_tick(tmp_path, WED + i * 30 * M, [_mkt("xyz", apr), _mkt("io", 0.0)], cfg=_hip3_cfg(**kw))["state"]
        else:
            state = xdp.run_cross_dex_paper_tick(
                None, state_dir=tmp_path, now_ms=WED + i * 30 * M, book_fetcher=lambda *_: _deep(),
                cfg=xdp.CrossDexPaperConfig(min_streak_spacing_hours=0.85, min_tick_interval_ms=1_200_000, idle_cash_lending_apr_pct=6.0, min_persistence_ticks=1, **kw),
                hl_quotes={"SOL": _q("hyperliquid", apr)}, lighter_quotes={"SOL": _q("lighter", 0.0, raw="7")},
            )["state"]  # fmt: skip
    (pos,) = state["positions"].values()
    assert pos["ewma_spread_apr_pct"] == pytest.approx(60.0 * 0.5 ** (2 / 24), abs=0.05)


def _record(ewma: float, last_ms: int, apr: float, now_ms: int, prev_tick_ms: int) -> tuple[bool, float, int]:
    ewmas, hist = {"a": ewma, "b": -ewma}, {"a": [[last_ms - H, ewma], [last_ms, ewma]], "b": [[last_ms - H, -ewma], [last_ms, -ewma]]}
    weight = 1.0 - 0.55 ** ((now_ms - prev_tick_ms) / (4 * H))
    warm = record_signed_spread(
        ewmas, hist, key="a", opposite_key="b", apr_pct=apr, ewma_weight=weight, now_ms=now_ms, min_spacing_ms=48 * M, window=48, prev_tick_ms=prev_tick_ms
    )  # fmt: skip
    assert ewmas["b"] == -ewmas["a"] and hist["b"] == [[t, -v] for t, v in hist["a"]]
    return warm, ewmas["a"], len(hist["a"])


def test_entry_ewma_of_a_returning_pair_starts_over() -> None:
    """TRX came back after 27 hours at 17.5% and its EWMA read 1.3%: the old value kept 93% of the weight."""
    prev = WED - 30 * M
    assert _record(-300.0, WED - 5 * DAY, 25.0, WED, prev) == (False, 25.0, 1)
    assert _record(300.0, WED - 27 * H, 17.5, WED, prev) == (False, 17.5, 1)
    # Three hours of absence: the weight of three hours, not of the last half hour.
    warm, value, points = _record(40.0, WED - 3 * H, 0.0, WED, prev)
    assert (warm, points) == (True, 3) and value == pytest.approx(40.0 * 0.55 ** (3 / 4), abs=1e-3)
    # Seen on every tick: the last point is 30 or 60 minutes old and nothing changes.
    for age in (30, 60):
        assert _record(40.0, WED - age * M, 0.0, WED, prev)[1] == pytest.approx(40.0 * 0.55 ** (1 / 8), abs=1e-3)


def test_old_ewma_does_not_open_a_thin_venue_on_the_first_tick(tmp_path: Path) -> None:
    key = "SOL@gate:short_hl"
    old = {"ewma_apr_by_key": {key: 300.0}, "spread_history_by_key": {key: [[WED - 5 * DAY, 300.0]]}}
    (tmp_path / "state.json").write_text(json.dumps({"equity_usd": 1e5, "last_tick_ms": WED - 30 * M, "positions": {}, **old}))
    state = cdx.run_cex_dex_paper_tick(
        state_dir=tmp_path, now_ms=WED, book_fetcher=lambda *_: _deep(),
        cfg=cdx.CexDexPaperConfig(idle_cash_lending_apr_pct=0.0, enabled_cex_venues=("gate",), entry_apr_pct=17.0, min_tick_interval_ms=1_200_000),
        hl_quotes={"SOL": _q("hyperliquid", 90.0)}, cex_quotes_by_venue={"gate": {"SOL": _q("gate", 0.0, raw="SOL_USDT", funding_interval_h=8.0)}},
    )["state"]
    assert state["positions"] == {} and state["ewma_apr_by_key"][key] == 90.0


# --------------------------------------------------------------------------- idle cash while the reserve is blocked


@pytest.mark.parametrize("sleeve", ["cex_dex_paper", "cross_dex_paper"])
def test_scheduled_books_earn_nothing_while_the_reserve_is_blocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sleeve: str) -> None:
    """The commands pass the live Tier-0 rate as a number, and the guard was asked only without one."""
    cfg = _prod_cfg(tmp_path, monkeypatch, sleeve)
    assert cfg.idle_cash_lending_apr_pct > 0.0

    def earned(peg_bps: float) -> float:
        root = tmp_path / str(peg_bps)
        _reserve_inputs(root, observed_ms=WED - H, peg_bps=peg_bps, peg_ms=WED)
        state_dir = root / f"hl_{sleeve}"
        state_dir.mkdir()
        doc = {"equity_usd": 5e4, "last_tick_ms": WED - H, "last_idle_accrual_ms": WED - H, "swept_treasury_usd": 5e4, "positions": {}}
        (state_dir / "state.json").write_text(json.dumps(doc))
        hl = {"SOL": _q("hyperliquid", 1.0)}
        if sleeve == "cex_dex_paper":
            state = cdx.run_cex_dex_paper_tick(
                state_dir=state_dir, cfg=cfg, now_ms=WED, hl_quotes=hl, cex_quotes_by_venue={"bybit": {"SOL": _q("bybit", 0.0)}}, book_fetcher=lambda *_: _deep()
            )["state"]
        else:
            state = xdp.run_cross_dex_paper_tick(None, state_dir=state_dir, cfg=cfg, now_ms=WED, hl_quotes=hl, lighter_quotes={"SOL": _q("lighter", 0.0)})["state"]
        return float(state["equity_usd"]) - 5e4

    assert earned(3.0) > 0.0 and earned(-180.0) == 0.0


def test_stat_arb_earns_nothing_on_a_passed_rate_while_the_reserve_is_blocked(tmp_path: Path) -> None:
    earned = {}
    for peg_bps in (3.0, -180.0):
        root = tmp_path / str(peg_bps)
        _reserve_inputs(root, observed_ms=WED - H, peg_bps=peg_bps, peg_ms=WED)
        (root / "hl_stat_arb_paper").mkdir()
        doc = {"equity_usd": 5e4, "free_cash_usd": 0.0, "swept_treasury_usd": 5e4, "last_tick_ms": WED - H, "last_idle_accrual_ms": WED - H, "positions": {}}
        (root / "hl_stat_arb_paper/state.json").write_text(json.dumps(doc))
        cfg = sap.StatArbPaperConfig(idle_cash_lending_apr_pct=5.27)
        state = sap.run_stat_arb_paper_tick(
            state_dir=root / "hl_stat_arb_paper", cfg=cfg, pairs=(), now_ms=WED, data_root=root, candle_closes={}, live_marks={}, funding_rates_h={}
        )["state"]  # fmt: skip
        earned[peg_bps] = state["cum_idle_yield_usd"]
    assert earned[3.0] > 0.0 and earned[-180.0] == 0.0


# --------------------------------------------------------------------------- cex_dex: settlement clock, liquidation


@pytest.mark.parametrize(
    ("venue", "interval_h", "minutes_to_settlement", "waits"),
    [("bybit", 8.0, 60, True), ("bybit", 8.0, 120, False), ("bybit", 4.0, 60, True), ("kraken_futures", 1.0, 18, False), ("deribit_usdc", 8.0, 18, False)],
)
def test_a_soft_exit_waits_for_the_coupon_of_its_own_venue(venue: str, interval_h: float, minutes_to_settlement: int, waits: bool) -> None:
    """At 07:42 UTC an hourly Kraken pair waited for the 08:00 coupon of Binance; at 11:00 a 4h Bybit pair did not wait for its own."""
    pos = {"cex_venue": venue, "cex_funding_interval_hours": interval_h, "cex_next_funding_ms": WED + minutes_to_settlement * M}
    tick = PairTick.__new__(PairTick)
    for name, value in (("cfg", cdx.CexDexPaperConfig(enforce_cex_settlement_clock=True)), ("ts_ms", WED)):
        object.__setattr__(tick, name, value)
    assert awaits_settlement(pos, tick=tick) is waits


def test_a_liquidated_cex_leg_loses_the_rest_of_its_margin(tmp_path: Path) -> None:
    """-30.5% on a 3x long: $340 of the $4,000 are left when the venue closes it at 5%, and the venue keeps them."""
    reasons, _ = _close_reasons(tmp_path / "p", px=69.5, cached_rate=0.05)
    assert reasons == ["split_margin_leg_liquidation"]
    row = pd.read_parquet(tmp_path / "p" / "trades.parquet").iloc[-1]
    # The hedge earned $3,660 on Hyperliquid, the CEX leg lost its whole $4,000 of margin.
    assert row["basis_pnl_usd"] == pytest.approx(3_660.0 - 4_000.0, abs=1.0)
    state = json.loads((tmp_path / "p" / "state.json").read_text())
    assert state["equity_usd"] == pytest.approx(1e5 + row["basis_pnl_usd"] + row["funding_pnl_usd"] - row["cost_usd"], abs=1.0)


# --------------------------------------------------------------------------- public CEX feeds


def test_okx_counts_down_to_the_coming_settlement(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cpp.time, "time", lambda: WED / 1000.0)
    row = {"instId": "SOL-USDT-SWAP", "fundingRate": "0.0001", "fundingTime": str(WED + H), "nextFundingTime": str(WED + 9 * H)}

    def quote(**kw: str) -> cds.DexMarketQuote:
        def handler(req: httpx.Request) -> httpx.Response:
            if req.url.path.endswith("funding-rate"):
                return httpx.Response(200, json={"code": "0", "data": [{**row, **kw}]})
            tick = {"instId": "SOL-USDT-SWAP", "last": "100", "bidPx": "99.9", "askPx": "100.1", "volCcy24h": "1000000"}
            return httpx.Response(200, json={"code": "0", "data": [tick] if req.url.path.endswith("tickers") else []})

        return cpp.fetch_okx_live_quotes(httpx.Client(transport=httpx.MockTransport(handler)))["SOL"]

    assert (quote().next_funding_ms, quote().funding_interval_h) == (WED + H, 8.0)
    assert quote(fundingTime=str(WED - 1), nextFundingTime=str(WED + 8 * H - 1)).next_funding_ms == WED + 8 * H - 1


def _mexc_client(rates: dict[str, str]) -> httpx.Client:
    def handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if path.endswith("/ticker"):
            data = [{"symbol": s, "lastPrice": "1", "fairPrice": "1", "fundingRate": r, "holdVol": "1e6", "amount24": "5e7"} for s, r in rates.items()]
            return httpx.Response(200, json={"success": True, "data": data})
        if "/funding_rate/" in path:
            symbol = path.rsplit("/", 1)[-1]
            return httpx.Response(200, json={"success": True, "data": {"symbol": symbol, "fundingRate": rates[symbol], "collectCycle": 4, "nextSettleTime": 4e12}})
        return httpx.Response(200, json={"success": True, "data": []})

    # Mock clients are cached by id(transport), and a new one can get the id of a collected one, with its intervals.
    cpp._MEXC_FUNDING_META_CACHE.clear()
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_mexc_rate_is_read_again_while_its_interval_is_cached() -> None:
    rates = {"SOL_USDT": "0.0001", "ZEC_USDT": "0.0001"}
    client = _mexc_client(rates)
    first = cpp.fetch_mexc_live_quotes(client)["SOL"]
    rates["SOL_USDT"] = "0.0009"
    second = cpp.fetch_mexc_live_quotes(client)["SOL"]
    assert (first.funding_interval_h, second.funding_interval_h) == (4.0, 4.0)
    assert second.funding_rate_h == pytest.approx(0.0009 / 4)


def test_mexc_asks_first_for_a_held_k_coin_in_upper_case() -> None:
    """The basis book holds ``KPEPE``; the quote is ``kPEPE``, and with one request the held coin must be the one asked."""
    client = _mexc_client({"SOL_USDT": "0.01", "PEPE_USDT": "0.0001"})
    quotes = cpp.fetch_mexc_live_quotes(client, held_coins=["KPEPE"], funding_meta_limit=1)
    assert (quotes["kPEPE"].interval_verified, quotes["SOL"].interval_verified) == (True, False)
