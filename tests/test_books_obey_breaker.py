"""Every paper book stops opening and growing positions while the breaker stops the fund, and keeps closing them."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any

import httpx
import pytest

from hl_quant import hl_listing_short_paper as lsp
from hl_quant import hl_promoted_alpha_pool_paper as pool
from hl_quant import hl_xs_meta_combiner as combiner
from hl_quant import hl_xsec_alpha_paper as xsec
from hl_quant import paper_tracker
from hl_quant.apps.cex_dex_basis import CexDexBasisConfig, run_cex_dex_basis_paper_tick
from hl_quant.apps.crowding_fade import CrowdingFadeConfig, run_crowding_fade_paper_tick
from hl_quant.apps.hip3_equity_rv import Hip3EquityRvConfig, run_hip3_equity_rv_paper_tick
from hl_quant.apps.hip3_tradfi_mm import Hip3TradfiMmConfig, run_hip3_tradfi_mm_paper_tick
from hl_quant.apps.hlp_flow_liq import HlpFlowLiqConfig, run_hlp_flow_liq_paper_tick
from hl_quant.apps.mm_paper import idle
from hl_quant.apps.mm_paper import tick as mm_tick
from hl_quant.apps.options_vrp import OptionsVrpConfig, run_options_vrp_paper_tick
from hl_quant.hl_boros_paper import run_boros_paper_tick
from hl_quant.hl_micro_alpha_paper import MicroAlphaPaperConfig, run_micro_alpha_paper_tick
from tests.invariants.carry_golden import (
    GOLDEN_DIR,
    INPUTS_DIR,
    decode,
    first_mismatch,
    load_scenario,
    materialize_files,
    render_scenario,
    scenario_names,
)
from tests.test_audit_dec24_mm import COIN as MM_COIN
from tests.test_audit_dec24_mm import QUEUE as MM_QUEUE
from tests.test_audit_dec24_mm import _seed as _seed_mm
from tests.test_crowding_fade_paper import _sample_20_coin_universe
from tests.test_hip3_equity_rv_paper import _make_sample_market
from tests.test_hip3_tradfi_mm_paper import NVDA, REG_MS, STEP_MS, _swept
from tests.test_hl_boros_paper import _make_market
from tests.test_hl_micro_alpha_paper import _make_cluster, _make_micro_row
from tests.test_hl_paper_tracker import _flat_quotes, _synthetic_market
from tests.test_hl_xsec_alpha_paper import _make_synthetic_market
from tests.test_hlp_flow_liq_paper import _onchain, _universe
from tests.test_options_vrp_paper import _flat_closes, _sample_chain
from tests.test_promoted_alpha_pool import CLV_8FEAT_STRATEGY, _make_synthetic_live_inputs, _write_model_bundle
from tests.test_wave7_listing_short_and_autopilot import DAY, HOUR
from tests.test_wave7_listing_short_and_autopilot import T0 as LISTING_T0
from tests.test_wave7_listing_short_and_autopilot import _daily_candle, _open_listing_short_position, _Wave7FakeHL

FUND = "h6_critical_stress"
TESTNET = "drawdown_kill_switch"
T0 = 1_798_128_000_000


def _trip(root: Path, now_ms: int, code: str = FUND) -> None:
    doc = {"tripped": True, "severity": "halted", "reasons": [{"code": code}], "evaluated_at_ms": now_ms}
    root.mkdir(parents=True, exist_ok=True)
    (root / "circuit_breaker.json").write_text(json.dumps(doc), encoding="utf-8")


def _release(root: Path) -> None:
    (root / "circuit_breaker.json").unlink()


# --------------------------------------------------------------------------- carry books and pairs (recorded ticks)

CARRY = ("cex_dex", "cross_dex", "hip3", "spot_perp", "stat_arb")


def _carry_scenarios() -> list[str]:
    return [n for n in scenario_names() if n.split("run_")[1].split("_paper")[0] in CARRY]


def _replay(name: str, root: Path, code: str | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """State before and the tick result, with the breaker tripped for ``code`` next to the book's folder."""
    scenario = load_scenario(INPUTS_DIR / f"{name}.json")
    state_dir = decode(scenario["kwargs"]["state_dir"], [], root)
    materialize_files(root, scenario["files"])
    state_path = state_dir / "state.json"
    try:
        before = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    except ValueError:
        before = {}
    if code:
        _trip(state_dir.parent, scenario["now_ms"], code)
    return before, json.loads(render_scenario(scenario, root))["result"]


def _trades(result: dict[str, Any]) -> list[dict[str, Any]]:
    return result.get("trades") or result.get("trades_this_tick") or []


def _size(pos: dict[str, Any]) -> float:
    keys = ("hl_qty", "short_qty", "qty", "qty_a", "leg_notional_usd", "notional_usd")
    return next((abs(float(pos[k])) for k in keys if pos.get(k) is not None), 0.0)


@pytest.mark.parametrize("name", _carry_scenarios())
def test_carry_book_opens_nothing_but_closes_and_accrues_as_usual(name: str, tmp_path: Path) -> None:
    free = json.loads((GOLDEN_DIR / f"{name}.txt").read_text(encoding="utf-8"))["result"]
    before, halted = _replay(name, tmp_path / "fund" / "root", FUND)
    if halted.get("status") != "ok":
        assert first_mismatch(free, halted) is None
        return
    held = before.get("positions") if isinstance(before.get("positions"), dict) else {}
    after = halted["state"]["positions"]
    assert set(after) <= set(held or {})
    assert not [t for t in _trades(halted) if t["action"] == "OPEN"]
    for key, pos in after.items():
        assert _size(pos) <= _size(held[key]) * (1 + 1e-6)
    exits = [t for t in _trades(free) if t["action"] != "OPEN" and "switch" not in str(t.get("reason"))]
    kept = [t for t in _trades(halted) if t["action"] != "OPEN"]
    assert [(t["action"], t.get("reason")) for t in kept] == [(t["action"], t.get("reason")) for t in exits]
    assert halted["state"]["cum_funding_usd"] == pytest.approx(free["state"]["cum_funding_usd"], abs=1e-6)
    if not halted["state"].get("nav_guard_pending_ms"):
        assert halted["state"]["entry_halt"] == {"reason": FUND, "since_ms": load_scenario(INPUTS_DIR / f"{name}.json")["now_ms"]}
    if any(t["action"] == "OPEN" for t in _trades(free)):
        # The same entries go through when only the Testnet account is in trouble.
        _, testnet = _replay(name, tmp_path / "testnet" / "root", TESTNET)
        assert first_mismatch(free, testnet) is None


def test_recorded_carry_ticks_cover_entries_and_exits_of_every_book() -> None:
    seen: dict[str, set[str]] = {book: set() for book in CARRY}
    for name in _carry_scenarios():
        free = json.loads((GOLDEN_DIR / f"{name}.txt").read_text(encoding="utf-8"))["result"]
        seen[name.split("run_")[1].split("_paper")[0]] |= {t["action"] for t in _trades(free)}
    for book, actions in seen.items():
        assert {"OPEN", "CLOSE"} <= actions, book


# --------------------------------------------------------------------------- XS baskets

H = 3_600_000
XS_T0 = 1_796_256_000_000
XS_CFG = xsec.XSecAlphaConfig(target_gross_leverage=1.5, rebalance_interval_hours=12.0, idle_cash_lending_apr_pct=6.0)
SHOCKS = {"SOL": +0.18, "HYPE": +0.14, "SUI": -0.16, "NEAR": -0.12}


def _legs(result: dict[str, Any]) -> dict[str, float]:
    return {c: float(p["signed_notional_usd"]) for c, p in result["state"]["positions"].items()}


def _quantities(result: dict[str, Any]) -> dict[str, float]:
    return {c: float(p["qty"]) for c, p in result["state"]["positions"].items()}


def _xs_tick(root: Path, now_ms: int, market: tuple[Any, Any, Any], **kwargs: Any) -> dict[str, Any]:
    ctxs, candles, funding = market
    return xsec.run_xsec_alpha_paper_tick(
        state_dir=root / "hl_xsec_alpha_paper", cfg=XS_CFG, now_ms=now_ms, live_ctxs=ctxs, candles_by_coin=candles,
        funding_by_coin=funding, **kwargs,
    )


def _open_basket(root: Path) -> tuple[dict[str, Any], tuple[Any, Any, Any]]:
    market = _make_synthetic_market(now_ms=XS_T0, shock_last_24h=SHOCKS)
    opened = _xs_tick(root, XS_T0, market)
    assert len(opened["state"]["positions"]) >= 8
    return opened, market


def _moved(market: tuple[Any, Any, Any], hours: int, **moves: float) -> tuple[Any, Any, Any]:
    """The same market later: marks moved, one more funding settlement an hour."""
    ctxs = {c: {**x, "mark_px": x["mark_px"] * moves.get(c, 1.0)} for c, x in market[0].items()}
    funding = {
        c: [*rows, *({"time": XS_T0 + i * H, "fundingRate": 0.0001, "premium": 0.0} for i in range(1, hours + 1))]
        for c, rows in market[2].items()
    }
    return ctxs, market[1], funding


def _assert_only_reduced(before: dict[str, float], after: dict[str, float]) -> None:
    assert set(after) <= set(before)
    for coin, qty in after.items():
        assert qty * before[coin] > 0 and abs(qty) <= abs(before[coin]) * (1 + 1e-6), coin


def test_halted_basket_is_not_opened_and_opens_after_the_halt(tmp_path: Path) -> None:
    market = _make_synthetic_market(now_ms=XS_T0, shock_last_24h=SHOCKS)
    _trip(tmp_path, XS_T0)
    halted = _xs_tick(tmp_path, XS_T0, market, force_rebalance=True)
    assert halted["state"]["positions"] == {} and halted["state"]["entry_halt"]["reason"] == FUND
    _release(tmp_path)
    later = _xs_tick(tmp_path, XS_T0 + H, market)
    assert len(later["state"]["positions"]) >= 8 and "entry_halt" not in later["state"]


def test_testnet_trouble_does_not_stop_a_basket(tmp_path: Path) -> None:
    _trip(tmp_path, XS_T0, TESTNET)
    _open_basket(tmp_path)


def test_due_rebalance_of_a_halted_basket_waits_without_breaking_the_hedge(tmp_path: Path) -> None:
    opened, market = _open_basket(tmp_path)
    t1 = XS_T0 + 12 * H
    flipped = _make_synthetic_market(now_ms=t1, seed=99, shock_last_24h={c: -v for c, v in SHOCKS.items()})
    flipped = ({c: {**x, "mark_px": market[0][c]["mark_px"]} for c, x in flipped[0].items()}, *flipped[1:])
    _trip(tmp_path, t1)
    halted = _xs_tick(tmp_path, t1, flipped)
    assert halted["tick"]["did_rebalance"] is False and halted["trades"] == []
    assert _quantities(halted) == pytest.approx(_quantities(opened))
    assert all(p["cum_funding_usd"] != 0.0 for p in halted["state"]["positions"].values())
    assert halted["tick"]["tick_reserve_yield_usd"] > 0.0
    _release(tmp_path)
    resumed = _xs_tick(tmp_path, t1 + H, flipped)
    assert resumed["tick"]["did_rebalance"] is True and resumed["trades"]


def test_stop_in_a_halted_basket_closes_the_leg_and_trims_the_other_side(tmp_path: Path) -> None:
    opened, market = _open_basket(tmp_path)
    assert _legs(opened)["SOL"] < 0
    _trip(tmp_path, XS_T0 + H)
    halted = _xs_tick(tmp_path, XS_T0 + H, _moved(market, 1, SOL=1.18))
    assert "SOL" not in halted["state"]["positions"]
    _assert_only_reduced(_quantities(opened), _quantities(halted))
    legs = _legs(halted)
    assert sum(abs(v) for v in legs.values()) < sum(abs(v) for v in _legs(opened).values())
    assert abs(sum(legs.values())) <= 0.02 * halted["state"]["equity_usd"] + 1.0
    assert [t for t in halted["trades"] if t["action"] == "CLOSE" and t["coin"] == "SOL"]


def test_drift_of_a_halted_basket_is_recentred_by_reductions_only(tmp_path: Path) -> None:
    opened, market = _open_basket(tmp_path)
    longs = {c: 1.06 for c, v in _legs(opened).items() if v > 0}
    _trip(tmp_path, XS_T0 + H)
    halted = _xs_tick(tmp_path, XS_T0 + H, _moved(market, 1, **longs))
    assert halted["tick"]["did_rebalance"] is False and halted["trades"]
    _assert_only_reduced(_quantities(opened), _quantities(halted))
    assert abs(sum(_legs(halted).values())) <= 0.02 * halted["state"]["equity_usd"] + 1.0


def test_drawdown_exit_of_a_halted_basket_still_flattens_it(tmp_path: Path) -> None:
    _, market = _open_basket(tmp_path)
    path = tmp_path / "hl_xsec_alpha_paper" / "state.json"
    state = json.loads(path.read_text())
    path.write_text(json.dumps({**state, "hwm_equity_usd": state["equity_usd"] * 1.2}))
    _trip(tmp_path, XS_T0 + H)
    assert _xs_tick(tmp_path, XS_T0 + H, _moved(market, 1))["state"]["positions"] == {}


def test_every_combiner_book_and_shadow_obeys_the_breaker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = 1_796_500_000_000
    market = _make_synthetic_market(now_ms=now, n_hours=800, shock_last_24h=SHOCKS)
    monkeypatch.setattr(xsec, "fetch_xsec_live_inputs", lambda *_a, **_k: market)
    dvol = {"ok": True, "btc_dvol": 52.0, "btc_dvol_24h_ratio": 1.01}

    def run(now_ms: int) -> dict[str, Any]:
        res = combiner.run_xs_meta_combiner_tick(
            data_root=tmp_path, now_ms=now_ms, btc_dvol_snap=dvol, rebalance_shadows=True, force_rebalance=True
        )
        shadows = res["state"]["rebalance_shadow"]
        return {k: v["open_positions"] for k, v in {**res["sleeve_results"], **shadows}.items()}

    _trip(tmp_path, now)
    halted = run(now)
    assert len(halted) > len(combiner.XS_SLEEVE_SPECS) and not any(halted.values())
    for _sid, folder, _factory in combiner.XS_SLEEVE_SPECS:
        assert json.loads((tmp_path / folder / "state.json").read_text())["entry_halt"]["reason"] == FUND
    _release(tmp_path)
    resumed = run(now + H)
    assert sum(1 for n in resumed.values() if n) >= 4


def test_halted_promoted_pool_trades_nothing_but_keeps_scoring_its_models(tmp_path: Path) -> None:
    registry = tmp_path / "registry"
    model = _write_model_bundle(
        registry, public_id="hl_clv001", name="clv_test_v1", direction="intraday_structure", source=CLV_8FEAT_STRATEGY, tier="shadow"
    )
    doc = {"schema": "hl_promoted_alpha_registry_v1", "updated_at_utc": "2026-12-09T18:00:00Z", "models": [model]}
    (registry / "registry.json").write_text(json.dumps({**doc, "last_replenished_date_utc": "2026-12-09"}))
    now, ctxs, candles, funding = _make_synthetic_live_inputs(hours=240)
    book = tmp_path / "paper" / "hl_promoted_alpha_pool_paper"
    _trip(book.parent, now)
    res = pool.run_promoted_alpha_pool_paper_tick(
        state_dir=book, cfg=pool.default_promoted_alpha_pool_config(registry_dir=str(registry)), now_ms=now,
        live_ctxs=ctxs, candles_by_coin=candles, funding_by_coin=funding, force_rebalance=True,
    )
    assert res["state"]["positions"] == {} and res["state"]["entry_halt"]["reason"] == FUND
    assert json.loads((book / "pool_summary.json").read_text())["active_models"] == 1


# --------------------------------------------------------------------------- books that enter on a signal


def _basis(d: Path, now: int, *, stop: bool = False) -> dict[str, Any]:
    cfg = CexDexBasisConfig(
        starting_capital_usd=50_000.0, entry_basis_bps=20.0, exit_basis_bps=4.0, min_persist_ticks=1,
        min_aligned_funding_apr_pct=0.0, require_multi_venue_consensus=False,
    )
    hl_px = 60_010.0 if stop else 60_180.0
    hl = {"BTC": {"mark_px": hl_px, "funding_apr_pct": 15.0, "day_vol_usd": 500e6, "oi_usd": 200e6}}
    cex = {"binance": {"BTC": {"mark_px": 60_000.0, "funding_apr_pct": 8.0, "day_vol_usd": 900e6, "oi_usd": 500e6}}}
    return run_cex_dex_basis_paper_tick(None, state_dir=d, cfg=cfg, now_ms=now, hl_quotes=hl, cex_quotes=cex)["state"]


def _crowding(d: Path, now: int, *, stop: bool = False) -> dict[str, Any]:
    universe = _sample_20_coin_universe()
    if stop:  # the crowded side runs on, the washed-out side falls on
        universe = {c: {**x, "mark_px": x["mark_px"] * (1.6 if x["funding_apr_pct"] > 0 else 0.6)} for c, x in universe.items()}
    return run_crowding_fade_paper_tick(None, state_dir=d, cfg=CrowdingFadeConfig(), now_ms=now, universe=universe)["state"]


def _hlp_flow(d: Path, now: int, *, stop: bool = False) -> dict[str, Any]:
    regime = "TOXIC_INFORMED_FLOW" if stop else "CALM"
    return run_hlp_flow_liq_paper_tick(
        None, state_dir=d, cfg=HlpFlowLiqConfig(), now_ms=now, universe_override=_universe(),
        onchain_snapshot=_onchain(now, regime=regime),
    )["state"]


def _equity_rv(d: Path, now: int, *, stop: bool = False) -> dict[str, Any]:
    ctx, closes = _make_sample_market()
    if stop:
        moves = {"xyz:NVDA": 1.4, "xyz:MU": 0.6, "xyz:AAPL": 1.4, "xyz:TSLA": 0.6}
        ctx = {s: {**x, "mark_px": x["mark_px"] * moves.get(s, 1.0)} for s, x in ctx.items()}
    cfg = Hip3EquityRvConfig(max_dd_stop_pct=5.0)
    return run_hip3_equity_rv_paper_tick(None, state_dir=d, cfg=cfg, now_ms=now, market_ctx=ctx, closes_by_sym=closes)["state"]


def _options(d: Path, now: int, *, stop: bool = False) -> dict[str, Any]:
    chain = _sample_chain(T0, iv_pct=55.0)
    # Buying the condor back costs a fraction of its credit: the take-profit exit.
    chain = [q.__class__(**{**asdict(q), "mark_price_usd": q.mark_price_usd * (0.2 if stop else 1.0)}) for q in chain]
    return run_options_vrp_paper_tick(
        None, state_dir=d, cfg=OptionsVrpConfig(underlyings=("BTC",)), now_ms=now, chains_by_coin={"BTC": chain},
        closes_by_coin={"BTC": _flat_closes()}, funding_rates_by_coin={"BTC": 0.0001},
    )["state"]


def _boros(d: Path, now: int, *, stop: bool = False) -> dict[str, Any]:
    quote = {"best_bid": 6.0, "best_ask": 7.9, "floating": 29.2, "mark": 7.9}
    market = _make_market(market_id=1, symbol="HL-HYPE", underlying="HYPE", days_to_maturity=0.0 if stop else 30.0, **quote)
    return run_boros_paper_tick(state_dir=d, now_ms=now, snapshot={"observed_at_ms": now, "markets": [market.to_dict()]})["state"]


def _micro(d: Path, now: int, *, stop: bool = False) -> dict[str, Any]:
    row = asdict(_make_micro_row("ETH", oi_usd=50_000_000.0, net_capture_5m_bps=8.0, mark_px=2_997.0 if stop else 3_000.0))
    snapshot = {"observed_at_ms": now, "clusters": [], "funding_micro": [row]}
    state = run_micro_alpha_paper_tick(state_dir=d, now_ms=now, snapshot=snapshot)["state"]
    return {**state, "positions": state["settlement_positions"]}


Book = Callable[..., dict[str, Any]]
BOOKS: dict[str, Book] = {
    "cex_dex_basis": _basis,
    "crowding_fade": _crowding,
    "hlp_flow_liq": _hlp_flow,
    "hip3_equity_rv": _equity_rv,
    "options_vrp": _options,
    "boros": _boros,
    "micro_alpha": _micro,
}


@pytest.mark.parametrize("book", BOOKS.values(), ids=BOOKS)
def test_book_enters_only_without_a_halt(tmp_path: Path, book: Book) -> None:
    _trip(tmp_path, T0)
    halted = book(tmp_path / "book", T0)
    assert not halted["positions"] and halted["entry_halt"] == {"reason": FUND, "since_ms": T0}
    _trip(tmp_path, T0 + H, TESTNET)
    opened = book(tmp_path / "book", T0 + H)
    assert opened["positions"] and "entry_halt" not in opened


@pytest.mark.parametrize("book", BOOKS.values(), ids=BOOKS)
def test_halted_book_holds_accrues_and_exits(tmp_path: Path, book: Book) -> None:
    opened = book(tmp_path / "book", T0)
    assert opened["positions"]
    _trip(tmp_path, T0 + H)
    if book is not _micro:  # its settlement trade lives for minutes, the next tick is already the exit
        held = book(tmp_path / "book", T0 + H)
        assert len(held["positions"]) == len(opened["positions"]) and held["entry_halt"]["since_ms"] == T0 + H
        assert held["equity_usd"] != opened["equity_usd"]
    closed = book(tmp_path / "book", T0 + 2 * H, stop=True)
    assert not closed["positions"] and closed["entry_halt"]["reason"] == FUND


def test_resting_bounce_order_is_pulled_and_its_open_position_still_exits(tmp_path: Path) -> None:
    cfg = MicroAlphaPaperConfig(h2_min_wall_usd=25_000_000.0, h2_max_wall_dist_pct=3.0, h2_default_offset_pct=2.0)

    def tick(name: str, hour: int, px: float) -> dict[str, Any]:
        cluster = asdict(_make_cluster("SOL", mark_px=px, long_0_2=30_000_000.0, nearest_long_dist_pct=-1.5))
        snapshot = {"observed_at_ms": T0 + hour * H, "clusters": [cluster], "funding_micro": []}
        return run_micro_alpha_paper_tick(state_dir=tmp_path / name, cfg=cfg, now_ms=T0 + hour * H, snapshot=snapshot)

    assert tick("a", 0, 100.0)["state"]["positions"]["SOL"]["status"] == "resting_alo"
    tick("b", 0, 100.0)
    assert tick("b", 1, 96.5)["state"]["positions"]["SOL"]["status"] == "open"
    _trip(tmp_path, T0 + 2 * H)
    pulled = tick("a", 2, 100.0)
    assert pulled["state"]["positions"] == {}
    assert [(t["action"], t["reason"]) for t in pulled["trades"]] == [("CANCEL", "circuit_breaker")]
    stopped = tick("b", 2, 95.0)
    assert stopped["state"]["positions"] == {} and stopped["trades"][0]["reason"] == "stop_loss"


def test_listing_waits_out_the_halt_and_an_open_short_still_stops(tmp_path: Path) -> None:
    hl = _Wave7FakeHL()
    cfg = lsp.ListingShortConfig(starting_capital_usd=100_000.0)

    def tick(now_ms: int) -> dict[str, Any]:
        lsp.run_listing_short_paper_tick(client, state_dir=tmp_path / "book", cfg=cfg, now_ms=now_ms)
        return json.loads((tmp_path / "book" / "state.json").read_text())

    with httpx.Client(transport=httpx.MockTransport(hl.handler)) as client:
        entry_ms = _open_listing_short_position(hl, client, tmp_path / "book", cfg)
        hl.universe.append({"name": "LATER"})
        hl.marks["LATER"] = 1.0
        tick(entry_ms + HOUR)
        first = entry_ms + HOUR - (entry_ms + HOUR) % DAY
        hl.daily["LATER"] = [_daily_candle(first, 1.0, 15_000_000), _daily_candle(first + DAY, 1.0, 15_000_000)]
        now = first + 2 * DAY + HOUR
        assert LISTING_T0 < entry_ms < now
        _trip(tmp_path, now)
        hl.marks["NEW"] = 2.05
        halted = tick(now)
        assert halted["positions"] == {} and halted["closed_trades_count"] == 1
        assert halted["pending"]["LATER"]["status"] == "circuit_breaker" and halted["entry_halt"]["reason"] == FUND
        _release(tmp_path)
        assert set(tick(now + HOUR)["positions"]) == {"LATER"}


def test_halted_hip3_maker_quotes_only_to_unload(tmp_path: Path) -> None:
    def tick(name: str, step: int, snaps: list[dict[str, Any]]) -> dict[str, Any]:
        return run_hip3_tradfi_mm_paper_tick(
            None, state_dir=tmp_path / name, cfg=Hip3TradfiMmConfig(), now_ms=REG_MS + step * STEP_MS, market_snapshots=snaps
        )["state"]

    _trip(tmp_path, REG_MS)
    assert tick("flat", 0, [NVDA])["resting_quotes"] == {}
    _release(tmp_path)
    tick("long", 0, [NVDA])
    path = tmp_path / "long" / "state.json"
    state = json.loads(path.read_text())
    state["positions"] = {"xyz:NVDA": {"coin": "xyz:NVDA", "qty": 40.0, "mark_px": 140.0, "last_funding_ms": REG_MS}}
    state["resting_quotes"] = {}
    path.write_text(json.dumps(state))
    _trip(tmp_path, REG_MS + STEP_MS)
    halted = tick("long", 1, [NVDA])
    assert -40.0 < halted["resting_quotes"]["xyz:NVDA"]["qty"] < 0.0 and halted["entry_halt"]["reason"] == FUND
    assert 0.0 < tick("long", 2, _swept(NVDA))["positions"]["xyz:NVDA"]["qty"] < 40.0


def test_halted_metamodel_freezes_both_sides_of_the_hedge(tmp_path: Path) -> None:
    root = tmp_path / "paper"
    market = _synthetic_market(n_hours=400)
    _trip(root, 0)
    assert paper_tracker.run_paper_tick(market, _flat_quotes(market), state_dir=root / "new")["active_coins"] == 0
    _release(root)
    paper_tracker.run_paper_tick(market, _flat_quotes(market), state_dir=root / "book")
    before = json.loads((root / "book" / "state.json").read_text())["positions"]
    _trip(root, 0)
    later = _synthetic_market(n_hours=420)
    res = paper_tracker.run_paper_tick(later, _flat_quotes(later), state_dir=root / "book")
    after = json.loads((root / "book" / "state.json").read_text())
    assert res["turnover"] == 0.0 and res["trades_count"] == 0 and res["fund_pnl_usd"] != 0.0
    assert after["entry_halt"]["reason"] == FUND
    assert {c: p["hl_qty"] for c, p in after["positions"].items()} == pytest.approx({c: p["hl_qty"] for c, p in before.items()})
    assert {c: p["cex_qty_by_venue"] for c, p in after["positions"].items()} == {c: p["cex_qty_by_venue"] for c, p in before.items()}


def test_halted_mm_queue_quotes_nothing_and_unwinds_its_inventory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = int(time.time() * 1000)
    row = {"inventory_usd": 90.0, "last_mid_px": 180.0, "net_pnl_usd": 0.0, "tkan_alpha_ic": -0.3}
    _seed_mm(tmp_path, row, observed_ms=now - H)
    book = {"levels": [[{"px": "179.9", "sz": "9"}], [{"px": "180.1", "sz": "9"}]]}
    monkeypatch.setattr(mm_tick, "make_client", lambda **_k: httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=book))))
    monkeypatch.setattr(mm_tick, "_fetch_hip3_markets_safe", lambda *_a, **_k: [])
    monkeypatch.setattr(mm_tick.mm, "discover_mm_target_coins", lambda *_a, **_k: (MM_COIN,))
    monkeypatch.setattr(mm_tick, "_prioritize_calibrated_coins", lambda _root, coins, **_k: coins)
    monkeypatch.setattr(idle, "fetch_mm_funding_apr_by_coin", lambda *_a, **_k: {MM_COIN: 10.0})
    events = tmp_path / "hl_onchain_events" / "latest_snapshot.json"
    events.parent.mkdir()
    events.write_text(json.dumps({"ts_ms": now, "h6_events": [{"coin": "BTC", "alert": True, "stress_type": "CRASH_BOOK_STRESS"}]}))
    _trip(tmp_path, now)
    mm_tick.run_mm_paper_tick(
        data_root=tmp_path, out_subdir=MM_QUEUE, coins="AUTO", hip3_growth_mode=True, maker_fee_bps=1.5, hip3_growth_only=None,
        min_book_spread_bps=1.2, exclude_compressed_majors=None, max_calibration_age_hours=3.0,
        require_fresh_calibration=True, max_quoting_half_spread_book_mult=6.0, max_quoting_half_spread_hard_cap_bps=20.0,
        refresh_cycles=1, refresh_interval_sec=0.05, persistent_ws=False, ws_duration_sec=1.0, quote_refresh_ms=350.0,
        state_flush_sec=5.0, adverse_pause_cooldown_min=60.0, us_open_toxicity_mult=2.5, mm_v31_hip3_growth=True,
        pause_on_us_open_equities=True, pause_on_weekend_equities=False, require_book_half_spread_ge_calibrated=False,
        enable_btc_dvol_guard=False, asset_vol_warn_sigma_1s_bps=10.0, asset_vol_halt_sigma_1s_bps=18.0,
        asia_toxicity_mult=1.5, weekend_spread_mult=1.0, max_quote_age_sec=2.0, bootstrap_missing_calibration=False,
        gamma=0.14, fast_scratch_age_sec=12.0,
    )
    doc = json.loads((tmp_path / MM_QUEUE / "summary.json").read_text())
    assert doc["summaries"][MM_COIN]["inventory_usd"] == 0.0 and doc["idle_reason"] == f"circuit_breaker:{FUND}"
