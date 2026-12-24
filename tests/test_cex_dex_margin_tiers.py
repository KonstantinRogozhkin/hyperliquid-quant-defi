"""Maintenance margin of the CEX leg: public tiers of the venues, their daily cache and what a failed source does."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_cex_dex_paper as cdx
from hl_quant.apps.cex_dex import margin_tiers as mt

H = 3_600_000
NOW = 1_797_436_440_000  # 2026-12-16 15:54 UTC

# Trimmed answers of 24 December 2026.
_ANSWERS: dict[str, Any] = {
    "/v5/market/risk-limit": {"result": {"list": [
        {"symbol": "TAOUSDT", "riskLimitValue": "100000", "maintenanceMargin": "0.01"},
        {"symbol": "TAOUSDT", "riskLimitValue": "10000", "maintenanceMargin": "0.009"},
    ]}},
    "/api/v5/public/instruments": {"code": "0", "data": [{"ctVal": "0.01", "ctMult": "1"}]},
    "/api/v5/public/position-tiers": {"code": "0", "data": [{"maxSz": "30000", "mmr": "0.0065"}, {"maxSz": "60000", "mmr": "0.01"}]},
    "/api/v4/futures/usdt/risk_limit_tiers": [
        {"risk_limit": "20000", "maintenance_rate": "0.01"}, {"risk_limit": "30000", "maintenance_rate": "0.015"},
    ],
    "/api/v2/mix/market/query-position-lever": {"code": "00000", "data": [
        {"endUnit": "10000", "keepMarginRate": "0.0100"}, {"endUnit": "100000", "keepMarginRate": "0.0150"},
    ]},
    "/api/v1/contract/detail": {"data": {
        "contractSize": 0.01, "riskLimitCustom": [{"maxVol": 170000, "mmr": 0.0023}, {"maxVol": 800000, "mmr": 0.004}],
    }},
    "/derivatives/api/v3/instruments": {"instruments": [{"symbol": "PF_TAOUSD", "marginLevels": [
        {"numNonContractUnits": 0.0, "maintenanceMargin": 0.01}, {"numNonContractUnits": 500000.0, "maintenanceMargin": 0.02},
    ]}]},
    "/public/products": {"data": {
        "leverageMargins": [{"index_id": 1015, "items": [
            {"notionalValueRv": 25000, "maintenanceMarginRateRr": "0.01"}, {"notionalValueRv": 65000, "maintenanceMarginRateRr": "0.015"},
        ]}],
        "perpProductsV2": [{"symbol": "TAOUSDT", "settleCurrency": "USDT", "leverageMargin": 1015}],
    }},
}  # fmt: skip


def _tiers(path: Path, asked: list[str], *, now_ms: int = NOW, answer: Callable[[str], Any] = _ANSWERS.get) -> mt.CexMarginTiers:
    def handler(req: httpx.Request) -> httpx.Response:
        asked.append(req.url.path)
        body = answer(req.url.path)
        return httpx.Response(500) if body is None else httpx.Response(200, json=body)

    return mt.CexMarginTiers(httpx.Client(transport=httpx.MockTransport(handler)), path, now_ms=now_ms)


@pytest.mark.parametrize(
    ("venue", "symbol", "at_9k", "at_60k"),
    [
        ("bybit", "TAOUSDT", 0.009, 0.01),
        ("okx", "TAO-USDT-SWAP", 0.0065, 0.01),  # 30 000 contracts of 0.01 TAO at $167 = $50 100
        ("gate", "TAO_USDT", 0.01, 0.015),  # above the last known tier its rate still applies
        ("bitget", "TAOUSDT", 0.01, 0.015),
        ("mexc", "TAO_USDT", 0.0023, 0.0023),
        ("kraken_futures", "PF_TAOUSD", 0.01, 0.01),
        ("phemex", "TAOUSDT", 0.01, 0.015),
    ],
)
def test_rate_of_the_tier_that_holds_the_leg(tmp_path: Path, venue: str, symbol: str, at_9k: float, at_60k: float) -> None:
    tiers = _tiers(tmp_path / "t.json", [])
    assert [tiers.rate(venue, symbol, coin="TAO", mark_px=167.0, notional_usd=n) for n in (9e3, 6e4)] == [at_9k, at_60k]


def test_tiers_in_contracts_use_the_price_of_one_token(tmp_path: Path) -> None:
    """``kPEPE`` is 1,000 tokens: 30 000 contracts are worth $50 100 at $167 a token, a thousandth of it at $0.167."""
    tiers = _tiers(tmp_path / "t.json", [])
    assert tiers.rate("okx", "PEPE-USDT-SWAP", coin="kPEPE", mark_px=167_000.0, notional_usd=60_000.0) == 0.01
    assert tiers.rate("okx", "CAT-USDT-SWAP", coin="CAT", mark_px=167_000.0, notional_usd=60_000.0) == 0.0065


def test_venues_without_public_tiers_are_not_asked(tmp_path: Path) -> None:
    asked: list[str] = []
    tiers = _tiers(tmp_path / "t.json", asked)
    for venue in ("binance", "deribit_usdc"):
        assert tiers.rate(venue, "TAOUSDT", coin="TAO", mark_px=167.0, notional_usd=1e4) is None
        assert not tiers.should_know(venue)
    assert asked == []


def test_a_venue_is_asked_once_a_day_and_an_hour_after_a_failure(tmp_path: Path) -> None:
    path, asked = tmp_path / "t.json", list[str]()

    def rate(hours: float, answer: Callable[[str], Any] = _ANSWERS.get) -> float | None:
        tiers = _tiers(path, asked, now_ms=NOW + int(hours * H), answer=answer)
        return tiers.rate("bybit", "TAOUSDT", coin="TAO", mark_px=167.0, notional_usd=9e3)

    assert [rate(0), rate(0.5), rate(23.9)] == [0.009] * 3 and len(asked) == 1
    # The endpoint dies: yesterday's tiers stay, and it is asked again in an hour.
    assert [rate(24, lambda _p: None), rate(24.5, lambda _p: None)] == [0.009] * 2 and len(asked) == 2
    assert rate(25) == 0.009 and len(asked) == 3
    assert rate(30) == 0.009 and len(asked) == 3


@pytest.mark.parametrize("rates", [("1.0", "1.0"), ("0", "0.01"), ("0.02", "0.01")])
def test_a_senseless_answer_does_not_replace_the_known_tiers(tmp_path: Path, rates: tuple[str, str]) -> None:
    path = tmp_path / "t.json"
    rows = [{"symbol": "TAOUSDT", "riskLimitValue": v, "maintenanceMargin": r} for v, r in zip(("10000", "100000"), rates, strict=True)]
    args: dict[str, Any] = {"coin": "TAO", "mark_px": 167.0, "notional_usd": 9e3}
    assert _tiers(path, []).rate("bybit", "TAOUSDT", **args) == 0.009
    broken = _tiers(path, [], now_ms=NOW + 25 * H, answer=lambda _p: {"result": {"list": rows}})
    assert broken.rate("bybit", "TAOUSDT", **args) == 0.009


# --------------------------------------------------------------------------- the paper tick


def _q(dex: str, apr: float, *, px: float, raw: str, **kw: Any) -> cds.DexMarketQuote:
    return cds.DexMarketQuote(
        dex=dex, coin="SOL", raw_symbol=raw, mark_px=px, funding_rate_h=apr / 100.0 / 8760.0, funding_apr_pct=apr,
        day_vol_usd=5e7, oi_usd=5e7, spread_bps=1.0, oracle_px=px, **{"funding_interval_h": 1.0, **kw},
    )  # fmt: skip


def _book(px: float) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    return [(px * (1 - 5e-5), 1000.0)], [(px * (1 + 5e-5), 1000.0)]


def _close_reasons(state_dir: Path, *, px: float, cached_rate: float | None, hl_max: int = 10, **pos_kw: Any) -> tuple[list[str], dict[str, Any]]:
    """A pair opened 3x at 100, short on Hyperliquid and long on Bybit, marked at ``px`` by the exit monitor."""
    ntl = 12_000.0
    pos = {
        "coin": "SOL", "cex_venue": "bybit", "cex_raw_symbol": "SOLUSDT", "short_hl": True, "hl_sign": -1.0,
        "cex_px_currency": "usdc", "leg_notional_usd": ntl, "hl_notional_usd": ntl, "cex_notional_usd": ntl,
        "hl_margin_usd": ntl / 3, "cex_margin_usd": ntl / 3, "margin_locked_usd": 2 * ntl / 3, "last_hl_px": 100.0,
        "last_cex_px": 100.0, "live_spread_apr_pct": 60.0, "ewma_spread_apr_pct": 60.0, "opened_ms": NOW - 30 * H,
        "last_accrual_ms": NOW - H // 2, "hours_held": 30.0, "cum_cost_usd": 4.0, **pos_kw,
    }  # fmt: skip
    pos = {k: v for k, v in pos.items() if v is not None}
    state_dir.mkdir(parents=True)
    doc = {"starting_capital_usd": 1e5, "equity_usd": 1e5, "last_tick_ms": NOW - H // 2, "positions": {"SOL": pos}}
    (state_dir / "state.json").write_text(json.dumps(doc), encoding="utf-8")
    if cached_rate is not None:
        cache = {"bybit": {"retry_ms": 0, "symbols": {"SOLUSDT": {"next_ms": NOW + H, "tiers": [[1e5, cached_rate]]}}}}
        (state_dir / "margin_tiers.json").write_text(json.dumps(cache), encoding="utf-8")
    res = cdx.run_cex_dex_paper_tick(
        state_dir=state_dir, now_ms=NOW, exit_only=True, book_fetcher=lambda *_: _book(px),
        cfg=cdx.CexDexPaperConfig(idle_cash_lending_apr_pct=0.0, min_tick_interval_ms=1_200_000, max_single_cex_venue_share=0.9),
        hl_quotes={"SOL": _q("hyperliquid", 60.0, px=px, raw="SOL", max_leverage=hl_max)},
        cex_quotes_by_venue={"bybit": {"SOL": _q("bybit", 0.0, px=px, raw="SOLUSDT", funding_interval_h=8.0)}},
    )  # fmt: skip
    return [t["reason"] for t in res["trades_this_tick"]], res["state"]["positions"]


@pytest.mark.parametrize(
    ("px", "cached_rate", "liquidated"),
    [
        (68.0, 0.0065, False),  # -32% leaves the 3x long 2% of margin: alive at the venue's real 0.65%
        (68.0, None, True),  # ... and gone at the 2.5% fallback
        (69.5, 0.05, True),  # -30.5% leaves 4.1%: gone on a thin coin whose venue wants 5%
        (69.5, None, False),
    ],
)
def test_cex_leg_is_liquidated_at_the_rate_of_its_venue(tmp_path: Path, px: float, cached_rate: float | None, liquidated: bool) -> None:
    reasons, _ = _close_reasons(tmp_path / "p", px=px, cached_rate=cached_rate)
    assert reasons == (["split_margin_leg_liquidation"] if liquidated else [])


def test_a_lost_source_does_not_close_a_pair_whose_rate_was_known(tmp_path: Path) -> None:
    _, held = _close_reasons(tmp_path / "a", px=100.0, cached_rate=0.0065)
    assert held["SOL"]["cex_mmr"] == 0.0065
    reasons, _ = _close_reasons(tmp_path / "b", px=68.0, cached_rate=None, cex_mmr=held["SOL"]["cex_mmr"])
    assert reasons == []


# --------------------------------------------------------------------------- leverage of a pair close to its liquidation


def _enter(
    state_dir: Path, monkeypatch: pytest.MonkeyPatch, *, max_leverage: int = 10, cached_rate: float | None = 0.0065, **cfg_kw: Any
) -> dict[str, Any]:
    """One entry tick on Bybit's live quotes whose risk-limit endpoint is down; returns the state after it."""
    if cached_rate is not None:
        cache = {"bybit": {"retry_ms": 0, "symbols": {"SOLUSDT": {"next_ms": NOW + H, "tiers": [[1e5, cached_rate]]}}}}
        state_dir.mkdir(parents=True)
        (state_dir / "margin_tiers.json").write_text(json.dumps(cache), encoding="utf-8")
    quote = _q("bybit", 0.0, px=100.0, raw="SOLUSDT", funding_interval_h=8.0)
    monkeypatch.setattr(cdx.cex, "fetch_bybit_live_quotes", lambda _c: {"SOL": quote})
    client = httpx.Client(transport=httpx.MockTransport(lambda _req: httpx.Response(500)))
    cfg: dict[str, Any] = {
        "enabled_cex_venues": ("bybit",), "entry_apr_pct": 10.0, "min_persistence_ticks": 1, "use_ewma_entry_gate": False,
        "idle_cash_lending_apr_pct": 0.0, "slot_notional_usd": 12_000.0,
    }  # fmt: skip
    return cdx.run_cex_dex_paper_tick(
        client, state_dir=state_dir, now_ms=NOW, book_fetcher=lambda *_: _book(100.0), usdt_usdc_fx=1.0,
        cfg=cdx.CexDexPaperConfig(**{**cfg, **cfg_kw}),
        hl_quotes={"SOL": _q("hyperliquid", 150.0, px=100.0, raw="SOL", max_leverage=max_leverage)},
    )["state"]  # fmt: skip


def _margin_rejections(state: dict[str, Any]) -> list[str]:
    return [r["detail"] for r in state.get("recent_gate_rejections") or [] if r["reason"] == "margin_cap"]


@pytest.mark.parametrize(
    ("kw", "leverage"),
    [
        ({"max_leverage": 10}, 3.0),
        ({"max_leverage": 5}, 3.0),
        ({"max_leverage": 3}, 2.0),  # 16.7% of maintenance is half of the 33.3% that a 3x leg starts with
        ({"max_leverage": 3, "per_leg_leverage": 2.5}, 2.5),  # the usual leverage stays when it already fits
        ({"max_leverage": 3, "per_leg_leverage": 3.5}, 2.0),
        ({"cached_rate": 0.2}, 2.0),  # the venue's side decides just as well
    ],
)
def test_pair_takes_the_largest_leverage_away_from_its_liquidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kw: dict[str, Any], leverage: float
) -> None:
    state = _enter(tmp_path / "p", monkeypatch, **kw)
    pos = state["positions"]["SOL"]
    assert pos["per_leg_leverage"] == leverage and _margin_rejections(state) == []
    assert pos["hl_margin_usd"] == pos["cex_margin_usd"] == pytest.approx(pos["leg_notional_usd"] / leverage)
    assert pos["margin_locked_usd"] == pytest.approx(2 * pos["leg_notional_usd"] / leverage)


@pytest.mark.parametrize(
    ("kw", "rejection"),
    [({"cached_rate": 0.25}, "mmr:bybit:25.0%"), ({"max_leverage": 2}, "mmr:hyperliquid:25.0%"), ({"cached_rate": None}, "mmr_unknown:bybit")],
)
def test_no_entry_where_even_2x_is_close_or_the_rate_is_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kw: dict[str, Any], rejection: str
) -> None:
    state = _enter(tmp_path / "p", monkeypatch, **kw)
    assert (state["positions"], _margin_rejections(state)) == ({}, [rejection])


def test_the_larger_margin_counts_against_the_venue_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A $12k leg needs $4k at 3x and $6k at 2x: a 5% limit on $100k of equity holds only the first."""
    kw: dict[str, Any] = {"max_single_cex_venue_share": 0.05}
    assert _enter(tmp_path / "a", monkeypatch, max_leverage=5, **kw)["positions"]
    state = _enter(tmp_path / "b", monkeypatch, max_leverage=3, **kw)
    assert (state["positions"], _margin_rejections(state)) == ({}, ["venue_cap:bybit"])


def test_the_roe_hurdle_is_measured_on_the_larger_margin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both pairs earn the same dollars: a hurdle between their returns on margin lets in only the 3x one."""
    kw: dict[str, Any] = {"stress_round_trip_mult": 1.25, "min_roe_excess_over_reserve_apr_pct": 0.0, "reserve_benchmark_apr_pct": 22.0}
    assert _enter(tmp_path / "a", monkeypatch, max_leverage=5, **kw)["positions"]
    state = _enter(tmp_path / "b", monkeypatch, max_leverage=3, **kw)
    assert state["positions"] == {}
    assert [r["reason"] for r in state["recent_gate_rejections"]] == ["roe_hurdle"]


def test_an_open_3x_pair_keeps_its_leverage_and_margin(tmp_path: Path) -> None:
    """The rule is for entries: a coin capped at 3x that is already held is marked, not re-margined."""
    _, held = _close_reasons(tmp_path / "p", px=100.0, cached_rate=0.0065, hl_max=3, per_leg_leverage=3.0)
    assert held["SOL"]["per_leg_leverage"] == 3.0 and held["SOL"]["hl_max_leverage"] == 3
    assert held["SOL"]["margin_locked_usd"] == pytest.approx(8_000.0, abs=5.0)


@pytest.mark.parametrize(("leverage", "liquidated"), [(3.0, True), (2.0, False)])
def test_a_2x_short_survives_the_move_that_liquidates_a_3x_one(tmp_path: Path, leverage: float, liquidated: bool) -> None:
    """At maxLeverage 3 Hyperliquid takes a 3x short at +14.3% and a 2x one at +28.6%."""
    margin = 12_000.0 / leverage
    kw = {"per_leg_leverage": leverage, "hl_margin_usd": margin, "cex_margin_usd": margin, "margin_locked_usd": 2 * margin}
    reasons, _ = _close_reasons(tmp_path / "p", px=120.0, cached_rate=0.0065, hl_max=3, **kw)
    assert reasons == (["split_margin_leg_liquidation"] if liquidated else [])


def test_a_pair_without_margin_fields_is_marked_at_its_own_leverage(tmp_path: Path) -> None:
    state_dir = tmp_path / "p"
    _, held = _close_reasons(
        state_dir, px=100.0, cached_rate=None, per_leg_leverage=2.0, hl_margin_usd=None, cex_margin_usd=None, margin_locked_usd=None
    )
    assert held["SOL"]["margin_locked_usd"] == pytest.approx(12_000.0, abs=5.0)
