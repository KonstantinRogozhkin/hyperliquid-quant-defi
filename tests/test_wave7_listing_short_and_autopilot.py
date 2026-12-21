"""Wave 7 regression tests for P0/P1 audit defects in Listing Short & Autopilot.

Covers:
1. P0 #1 (`hl_listing_short_paper`): intra-hour 1m/15m candle high stop-loss, conservative
   stop slippage & gap-through-stop pricing, live candle fetcher wiring, and deterministic
   `simulate_listing_short_minute_stop_replay` stress helper.
2. P0 #2 (`hl_listing_short_paper`): explicit `active -> missing_market -> confirmed_delisting`
   / `stale_missing_exit` market-status state machine with zero phantom profit on missing quotes.
3. P1 #3 (`hl_autopilot`): `SLEEVE_RISK_CLUSTERS`, sample-size-aware correlation shrinkage toward
   risk-cluster priors before Ledoit-Wolf + PSD projection, and `max_xs_cluster_weight` caps.
4. P1 #4 (`hl_autopilot`): uncertainty-adjusted rebalance payback gate discounting young/noisy
   sleeves being increased while preserving mature sleeves, risk-reducing moves, and Tier-0 parking.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_autopilot as ap
from hl_quant import hl_listing_short_paper as lsp

ROOT = Path(__file__).resolve().parents[1]
DAY = lsp.DAY_MS
HOUR = lsp.HOUR_MS
MINUTE = lsp.MINUTE_MS
T0 = 1_785_000_000_000 - (1_785_000_000_000 % DAY)  # clean UTC midnight


def _daily_candle(t: int, close: float, base_vol: float) -> dict[str, Any]:
    return {
        "t": t,
        "T": t + DAY - 1,
        "o": str(close),
        "h": str(close),
        "l": str(close),
        "c": str(close),
        "v": str(base_vol),
    }


def _bar(t: int, o: float, h: float, low: float, c: float, span_ms: int = 15 * MINUTE) -> dict[str, Any]:
    return {
        "t": t,
        "T": t + span_ms - 1,
        "o": str(o),
        "h": str(h),
        "l": str(low),
        "c": str(c),
        "v": "100000",
    }


class _Wave7FakeHL:
    def __init__(self) -> None:
        self.universe: list[dict[str, Any]] = [{"name": "BTC"}, {"name": "ETH"}]
        self.marks: dict[str, float] = {"BTC": 50_000.0, "ETH": 2_000.0}
        self.daily: dict[str, list[dict[str, Any]]] = {}
        self.hourly: dict[str, list[dict[str, Any]]] = {}
        self.intrahour: dict[str, list[dict[str, Any]]] = {}
        self.funding: dict[str, list[dict[str, Any]]] = {}
        self.candle_requests: list[dict[str, Any]] = []

    def handler(self, req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        t = body["type"]
        if t == "metaAndAssetCtxs":
            ctxs = [{"markPx": str(self.marks.get(a["name"], 0.0)), "funding": "0.0000125"} for a in self.universe]
            return httpx.Response(200, json=[{"universe": self.universe}, ctxs])
        if t == "candleSnapshot":
            self.candle_requests.append(body["req"])
            interval = body["req"]["interval"]
            coin = body["req"]["coin"]
            if interval == "1d":
                return httpx.Response(200, json=self.daily.get(coin, []))
            if interval == "1h":
                return httpx.Response(200, json=self.hourly.get(coin, []))
            return httpx.Response(200, json=self.intrahour.get(coin, []))
        if t == "fundingHistory":
            rows = [
                r
                for r in self.funding.get(body["coin"], [])
                if body["startTime"] <= r["time"] <= body["endTime"]
            ]
            return httpx.Response(200, json=rows)
        return httpx.Response(400)


def _open_listing_short_position(
    hl: _Wave7FakeHL,
    client: httpx.Client,
    state_dir: Path,
    cfg: lsp.ListingShortConfig,
    *,
    coin: str = "NEW",
    entry_px: float = 1.0,
) -> int:
    """Bootstrap, discover, and open a fresh listing short at ``T0 + 2*DAY + HOUR``."""
    lsp.run_listing_short_paper_tick(client, state_dir=state_dir, cfg=cfg, now_ms=T0 - DAY)
    hl.universe.append({"name": coin})
    hl.marks[coin] = entry_px
    hl.daily[coin] = [
        _daily_candle(T0, entry_px, 15_000_000 / entry_px),
        _daily_candle(T0 + DAY, entry_px, 15_000_000 / entry_px),
    ]
    lsp.run_listing_short_paper_tick(client, state_dir=state_dir, cfg=cfg, now_ms=T0 + HOUR)
    entry_ms = T0 + 2 * DAY + HOUR
    res = lsp.run_listing_short_paper_tick(client, state_dir=state_dir, cfg=cfg, now_ms=entry_ms)
    assert res["summary"]["open_positions"] == 1
    return entry_ms


def _load_script_module(rel_path: str, mod_name: str) -> Any:
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# =============================================================================================
# P0 #1 — Listing Short Intra-Hour High Stop-Loss & Gap Slippage
# =============================================================================================


def test_p0_1_intrahour_high_spike_triggers_stop_when_hourly_mark_reverts(tmp_path: Path) -> None:
    hl = _Wave7FakeHL()
    cfg = lsp.ListingShortConfig(starting_capital_usd=100_000.0, stop_loss_frac=1.0, stop_slippage_bps=50.0)
    with httpx.Client(transport=httpx.MockTransport(hl.handler)) as client:
        entry_ms = _open_listing_short_position(hl, client, tmp_path, cfg, entry_px=1.0)
        # Hourly snapshot mark reverted to $1.20 (+20%, well below +100% trigger),
        # while a 15m candle inside the hour wicked to $2.60 (+160% squeeze)!
        hl.marks["NEW"] = 1.20
        wick_candles = {
            "NEW": [
                _bar(entry_ms + 15 * MINUTE, 1.05, 1.40, 1.02, 1.35),
                _bar(entry_ms + 30 * MINUTE, 1.80, 2.60, 1.15, 1.20),
            ]
        }
        r_stop = lsp.run_listing_short_paper_tick(
            client,
            state_dir=tmp_path,
            cfg=cfg,
            now_ms=entry_ms + HOUR,
            candle_highs_by_coin=wick_candles,
        )

    assert r_stop["summary"]["open_positions"] == 0
    assert len(r_stop["closed_trades"]) == 1
    tr = r_stop["closed_trades"][0]
    assert tr["exit_reason"] == "catastrophe_stop"
    assert tr["stop_triggered_by"] == "intrahour_high"
    assert tr["max_intrahour_high_px"] == pytest.approx(2.60)
    # Trigger = 2.00; 50 bps slippage -> 2.01 (NOT reverted 1.20 mark!)
    assert tr["exit_px"] == pytest.approx(2.00 * (1.0 + 50.0 / 1e4), rel=1e-6)
    assert tr["price_pnl_usd"] < -10_000.0
    s = r_stop["summary"]
    assert s["equity_usd"] == pytest.approx(
        100_000.0 + s["realized_pnl_usd"] + s["funding_pnl_usd"] - s["costs_usd"], abs=0.05
    )


def test_p0_1_gap_open_through_stop_trigger_uses_conservative_gap_fill(tmp_path: Path) -> None:
    cfg = lsp.ListingShortConfig(stop_loss_frac=1.0, stop_slippage_bps=50.0)
    # Smooth cross: open 1.80 < trigger 2.00 <= high 2.60 -> fill at trigger * 1.005 = 2.01
    assert lsp.compute_stop_execution_price(
        1.0, cfg=cfg, mark_px=1.30, max_high_px=2.60, trigger_open_px=1.80
    ) == pytest.approx(2.01)
    # Gap-up open through stop: open 2.40 > trigger 2.00, high 2.65 -> fill at 2.40 * 1.005 = 2.412
    assert lsp.compute_stop_execution_price(
        1.0, cfg=cfg, mark_px=2.50, max_high_px=2.65, trigger_open_px=2.40
    ) == pytest.approx(2.40 * 1.005)
    # Extreme gap where open == high == 2.65: clamped up to max_high_px (2.65)
    assert lsp.compute_stop_execution_price(
        1.0, cfg=cfg, mark_px=2.65, max_high_px=2.65, trigger_open_px=2.65
    ) == pytest.approx(2.65)

    # Verify end-to-end tick executes gap fill on chronological first triggering bar
    hl = _Wave7FakeHL()
    cfg_live = lsp.ListingShortConfig(starting_capital_usd=100_000.0, stop_loss_frac=1.0, stop_slippage_bps=50.0)
    with httpx.Client(transport=httpx.MockTransport(hl.handler)) as client:
        entry_ms = _open_listing_short_position(hl, client, tmp_path, cfg_live, entry_px=1.0)
        hl.marks["NEW"] = 1.60
        gap_candles = {
            "NEW": [
                _bar(entry_ms + 15 * MINUTE, 1.10, 1.50, 1.05, 1.45),
                _bar(entry_ms + 30 * MINUTE, 2.40, 2.65, 2.30, 1.60),
            ]
        }
        res = lsp.run_listing_short_paper_tick(
            client,
            state_dir=tmp_path,
            cfg=cfg_live,
            now_ms=entry_ms + HOUR,
            candle_highs_by_coin=gap_candles,
        )
    assert res["closed_trades"][0]["exit_reason"] == "catastrophe_stop"
    assert res["closed_trades"][0]["exit_px"] == pytest.approx(2.40 * 1.005, rel=1e-6)


def test_p0_1_pre_entry_highs_ignored_and_candle_fetcher_and_cli_wired(tmp_path: Path) -> None:
    hl = _Wave7FakeHL()
    cfg = lsp.ListingShortConfig(starting_capital_usd=100_000.0, stop_loss_frac=1.0, stop_slippage_bps=50.0)
    fetcher_calls: list[tuple[str, int, int]] = []

    def _fetcher(coin: str, start_ms: int, end_ms: int) -> list[dict[str, Any]]:
        fetcher_calls.append((coin, start_ms, end_ms))
        return [
            # Pre-entry spike MUST be ignored (t < entry_ms)
            _bar(start_ms - 30 * MINUTE, 1.0, 5.0, 0.9, 1.0),
            # Post-entry calm bar
            _bar(start_ms + 15 * MINUTE, 1.0, 1.4, 0.95, 1.1),
        ]

    with httpx.Client(transport=httpx.MockTransport(hl.handler)) as client:
        entry_ms = _open_listing_short_position(hl, client, tmp_path, cfg, entry_px=1.0)
        hl.marks["NEW"] = 1.10
        r_ok = lsp.run_listing_short_paper_tick(
            client, state_dir=tmp_path, cfg=cfg, now_ms=entry_ms + HOUR, candle_fetcher=_fetcher
        )
        assert r_ok["summary"]["open_positions"] == 1
        assert fetcher_calls == [("NEW", entry_ms, entry_ms + HOUR)]

        # Verify fetch_intrahour_candles requests 1m on short spans and auto-widens to 15m on >3.1d spans
        hl.candle_requests.clear()
        lsp.fetch_intrahour_candles(client, "NEW", entry_ms, entry_ms + HOUR, interval="1m")
        lsp.fetch_intrahour_candles(client, "NEW", entry_ms, entry_ms + 5 * DAY, interval="1m")
        assert hl.candle_requests[0]["interval"] == "1m"
        assert hl.candle_requests[1]["interval"] == "15m"

    cli_mod = _load_script_module("scripts/analytics/run_hl_listing_short_paper_tick.py", "wave7_lsp_cli")
    params = inspect.signature(cli_mod.main).parameters
    assert params["stop_slippage_bps"].default.default == pytest.approx(50.0)
    assert params["use_intrahour_high_stop"].default.default is True
    assert params["intrahour_candle_interval"].default.default == "15m"
    assert params["max_missing_ticks"].default.default == 3
    assert params["missing_market_adverse_haircut_pct"].default.default == pytest.approx(10.0)


def test_p0_1_simulate_listing_short_minute_stop_replay_and_slippage_stress() -> None:
    entry_ms = T0 + 2 * DAY
    candles = [
        _bar(entry_ms + 1 * MINUTE, 1.00, 1.30, 0.98, 1.25, span_ms=MINUTE),
        _bar(entry_ms + 20 * MINUTE, 1.70, 2.50, 1.65, 1.85, span_ms=MINUTE),  # +150% wick!
        _bar(entry_ms + 60 * MINUTE, 1.30, 1.35, 1.10, 1.15, span_ms=MINUTE),  # reverted at :00
    ]
    btc_candles = [
        _bar(entry_ms + 1 * MINUTE, 50_000.0, 50_100.0, 49_900.0, 50_000.0, span_ms=MINUTE),
        _bar(entry_ms + 20 * MINUTE, 51_000.0, 51_200.0, 50_900.0, 51_000.0, span_ms=MINUTE),
        _bar(entry_ms + 60 * MINUTE, 48_000.0, 48_100.0, 47_900.0, 48_000.0, span_ms=MINUTE),
    ]
    rep = lsp.simulate_listing_short_minute_stop_replay(
        entry_px=1.0,
        entry_ms=entry_ms,
        candles=candles,
        notional_usd=10_000.0,
        btc_entry_px=50_000.0,
        btc_candles=btc_candles,
        slippage_bps_grid=(0.0, 50.0, 200.0, 500.0),
    )
    assert rep["exit_reason"] == "catastrophe_stop"
    assert rep["exit_ms"] == entry_ms + 20 * MINUTE
    assert rep["missed_by_hourly_close_check"] is True
    assert rep["gap_through_stop"] is False
    assert rep["max_adverse_excursion_pct"] == pytest.approx(150.0)
    assert rep["btc_exit_px"] == pytest.approx(51_000.0)
    assert rep["exit_px"] == pytest.approx(2.01)
    # Slippage stress monotonically worsens exit_px and net_pnl_usd
    stress = rep["slippage_stress"]
    assert len(stress) == 4
    assert [r["exit_px"] for r in stress] == sorted(r["exit_px"] for r in stress)
    assert stress[-1]["net_pnl_usd"] < stress[0]["net_pnl_usd"]

    # With intra-hour high stop disabled, hourly/bar closes never breach 2.00 -> missed stop
    rep_off = lsp.simulate_listing_short_minute_stop_replay(
        entry_px=1.0,
        entry_ms=entry_ms,
        candles=candles,
        cfg=lsp.ListingShortConfig(use_intrahour_high_stop=False),
    )
    assert rep_off["exit_reason"] == "open_at_end"


# =============================================================================================
# P0 #2 — Listing Short Missing-Market vs Delisting State Machine & Zero Phantom Profit
# =============================================================================================


def test_p0_2_missing_market_holds_with_stale_flag_then_recovers_without_spurious_delist(tmp_path: Path) -> None:
    hl = _Wave7FakeHL()
    cfg = lsp.ListingShortConfig(starting_capital_usd=100_000.0, max_missing_ticks=3, use_intrahour_high_stop=False)
    with httpx.Client(transport=httpx.MockTransport(hl.handler)) as client:
        entry_ms = _open_listing_short_position(hl, client, tmp_path, cfg, entry_px=1.0)
        # Active tick moves NEW to $0.80 (+$2,000 unrealized profit)
        hl.marks["NEW"] = 0.80
        r_act = lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=entry_ms + HOUR)
        unreal_before_missing = r_act["summary"]["unrealized_pnl_usd"]

        # API glitch: NEW temporarily disappears from universe for 2 ticks (< max_missing_ticks=3)
        hl.universe = [a for a in hl.universe if a["name"] != "NEW"]
        hl.marks.pop("NEW", None)
        r_m1 = lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=entry_ms + 2 * HOUR)
        st1 = json.loads((tmp_path / "state.json").read_text())
        assert r_m1["summary"]["open_positions"] == 1
        assert r_m1["summary"]["stale_positions_count"] == 1
        assert r_m1["closed_trades"] == []
        assert st1["positions"]["NEW"]["market_status"] == "missing_market"
        assert st1["positions"]["NEW"]["missing_ticks"] == 1
        assert st1["positions"]["NEW"]["stale_price"] is True
        # Zero new phantom profit while missing
        assert r_m1["summary"]["unrealized_pnl_usd"] == pytest.approx(unreal_before_missing, abs=0.01)

        r_m2 = lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=entry_ms + 3 * HOUR)
        st2 = json.loads((tmp_path / "state.json").read_text())
        assert r_m2["summary"]["open_positions"] == 1
        assert st2["positions"]["NEW"]["market_status"] == "missing_market"
        assert st2["positions"]["NEW"]["missing_ticks"] == 2
        assert st2["positions"]["NEW"]["stale_price"] is True

        # Market recovers on tick 3 -> back to active, counter reset!
        hl.universe.append({"name": "NEW"})
        hl.marks["NEW"] = 0.85
        r_rec = lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=entry_ms + 4 * HOUR)
        st_rec = json.loads((tmp_path / "state.json").read_text())
        assert r_rec["summary"]["open_positions"] == 1
        assert r_rec["summary"]["stale_positions_count"] == 0
        assert st_rec["positions"]["NEW"]["market_status"] == "active"
        assert st_rec["positions"]["NEW"]["missing_ticks"] == 0
        assert st_rec["positions"]["NEW"]["stale_price"] is False
        assert st_rec["positions"]["NEW"]["last_mark_px"] == pytest.approx(0.85)


def test_p0_2_stale_missing_exit_applies_adverse_haircut_and_never_books_phantom_profit(tmp_path: Path) -> None:
    hl = _Wave7FakeHL()
    cfg = lsp.ListingShortConfig(
        starting_capital_usd=100_000.0,
        max_missing_ticks=3,
        missing_market_adverse_haircut_pct=10.0,
        use_intrahour_high_stop=False,
    )
    with httpx.Client(transport=httpx.MockTransport(hl.handler)) as client:
        entry_ms = _open_listing_short_position(hl, client, tmp_path, cfg, entry_px=1.0)
        # Position looks +50% profitable ($0.50) before disappearing unconfirmed
        hl.marks["NEW"] = 0.50
        lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=entry_ms + HOUR)

        hl.universe = [a for a in hl.universe if a["name"] != "NEW"]
        hl.marks.pop("NEW", None)
        lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=entry_ms + 2 * HOUR)
        lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=entry_ms + 3 * HOUR)
        # Tick 3 missing -> stale_missing_exit with max(last_px=0.50, entry_px=1.00) * 1.10 = 1.10!
        r_exit = lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=entry_ms + 4 * HOUR)

    assert r_exit["summary"]["open_positions"] == 0
    assert len(r_exit["closed_trades"]) == 1
    tr = r_exit["closed_trades"][0]
    assert tr["exit_reason"] == "stale_missing_exit"
    assert tr["market_status"] == "stale_missing_exit"
    assert tr["exit_px_source"] == "missing_market_adverse_haircut"
    assert tr["exit_px"] == pytest.approx(1.10, rel=1e-6)
    # Must NOT book phantom +$5,000 profit from stale $0.50 mark!
    assert tr["price_pnl_usd"] == pytest.approx(-1_000.0, abs=1.0)
    assert tr["net_pnl_usd"] < -1_000.0

    # Also verify an already-losing position (last_mark_px=1.40 > entry_px=1.00) applies haircut on top of 1.40
    pos_losing = lsp.ListingPosition(
        coin="LOSE",
        entry_ms=0,
        entry_px=1.0,
        size=1000.0,
        notional_usd=1000.0,
        btc_entry_px=50_000.0,
        btc_size=0.03,
        day0_ms=0,
        first_days_volume_usd=3e7,
        last_mark_px=1.40,
    )
    assert lsp.conservative_missing_exit_price(pos_losing, cfg) == pytest.approx(1.40 * 1.10)


def test_p0_2_confirmed_delisting_settles_at_settlement_px_or_haircut(tmp_path: Path) -> None:
    # Case A: explicit settlement_px supplied alongside confirmed delisting (isDelisted=True)
    hl_a = _Wave7FakeHL()
    cfg = lsp.ListingShortConfig(
        starting_capital_usd=100_000.0,
        max_missing_ticks=3,
        missing_market_adverse_haircut_pct=10.0,
        use_intrahour_high_stop=False,
    )
    dir_a = tmp_path / "case_a"
    with httpx.Client(transport=httpx.MockTransport(hl_a.handler)) as client:
        entry_ms = _open_listing_short_position(hl_a, client, dir_a, cfg, entry_px=1.0)
        hl_a.marks["NEW"] = 0.70
        lsp.run_listing_short_paper_tick(client, state_dir=dir_a, cfg=cfg, now_ms=entry_ms + HOUR)
        for asset in hl_a.universe:
            if asset["name"] == "NEW":
                asset["isDelisted"] = True
        r_delist_a = lsp.run_listing_short_paper_tick(
            client,
            state_dir=dir_a,
            cfg=cfg,
            now_ms=entry_ms + 2 * HOUR,
            settlement_prices={"NEW": 0.65},
        )
    assert r_delist_a["summary"]["open_positions"] == 0
    tr_a = r_delist_a["closed_trades"][0]
    assert tr_a["exit_reason"] == "confirmed_delisting"
    assert tr_a["exit_px_source"] == "settlement_px"
    assert tr_a["exit_px"] == pytest.approx(0.65)
    assert tr_a["price_pnl_usd"] > 3_000.0

    # Case B: confirmed delisted via delisted_coins set WITHOUT settlement_px -> conservative haircut
    hl_b = _Wave7FakeHL()
    dir_b = tmp_path / "case_b"
    with httpx.Client(transport=httpx.MockTransport(hl_b.handler)) as client:
        entry_ms = _open_listing_short_position(hl_b, client, dir_b, cfg, entry_px=1.0)
        hl_b.marks["NEW"] = 0.55
        lsp.run_listing_short_paper_tick(client, state_dir=dir_b, cfg=cfg, now_ms=entry_ms + HOUR)
        r_delist_b = lsp.run_listing_short_paper_tick(
            client,
            state_dir=dir_b,
            cfg=cfg,
            now_ms=entry_ms + 2 * HOUR,
            delisted_coins={"NEW"},
        )
    assert r_delist_b["summary"]["open_positions"] == 0
    tr_b = r_delist_b["closed_trades"][0]
    assert tr_b["exit_reason"] == "confirmed_delisting"
    assert tr_b["exit_px_source"] == "conservative_delisting_haircut"
    assert tr_b["exit_px"] == pytest.approx(1.10)
    assert tr_b["price_pnl_usd"] < 0.0


# =============================================================================================
# P1 #3 — Autopilot Sample-Size-Aware Risk-Cluster Correlation Shrinkage & XS Cluster Cap
# =============================================================================================


def test_p1_3_risk_cluster_definitions_and_short_overlap_prior_shrinkage() -> None:
    # Verify complete cluster taxonomy
    for xs in (
        "xsec_alpha_paper",
        "xs_funding_shock_paper",
        "xs_session_vol_paper",
        "xs_clv_pressure_paper",
        "xs_funding_vr_paper",
    ):
        assert ap.SLEEVE_RISK_CLUSTERS[xs] == "xs_momentum_cluster"
    for carry in ("spot_perp_paper", "cross_dex_paper", "cex_dex_paper", "hip3_paper", "boros_paper"):
        assert ap.SLEEVE_RISK_CLUSTERS[carry] == "carry_cluster"
    assert ap.SLEEVE_RISK_CLUSTERS["stat_arb_paper"] == "stat_arb_cluster"
    assert ap.SLEEVE_RISK_CLUSTERS["micro_alpha_paper"] == "event_micro_cluster"
    assert ap.SLEEVE_RISK_CLUSTERS["listing_short_paper"] == "event_micro_cluster"
    assert ap.SLEEVE_RISK_CLUSTERS["mm_paper_queue"] == "mm_cluster"
    assert ap.SLEEVE_RISK_CLUSTERS["crisis_cta"] == "cta_cluster"
    assert ap.SLEEVE_RISK_CLUSTERS["tier0_reserve"] == "reserve_cluster"
    assert ap.SLEEVE_RISK_CLUSTERS["hlp_vault"] == "reserve_cluster"
    assert ap.SLEEVE_RISK_CLUSTERS["yield_stack"] == "reserve_cluster"

    # Build a 30-day return panel where two mature sleeves (xsec_alpha_paper, xs_funding_shock_paper)
    # share strong positive correlation, a third young XS sleeve (xs_funding_vr_paper) has ONLY 2 days
    # with sample correlation = -1.0 (extreme false diversification!), and a fourth has 0 overlap.
    rng = np.random.default_rng(7)
    dates = pd.date_range("2026-10-01", periods=30, freq="D", tz="UTC")
    factor = rng.normal(0.0, 0.01, size=30)
    xs_mature_1 = factor + rng.normal(0.0, 0.003, size=30)
    xs_mature_2 = factor + rng.normal(0.0, 0.003, size=30)
    carry_mature = rng.normal(0.0, 0.002, size=30)
    # Make last 2 days of xs_young strictly opposite sign to xs_mature_1 -> sample r == -1.0
    xs_young = [np.nan] * 28 + [-float(xs_mature_1[-2]), -float(xs_mature_1[-1])]
    xs_zero_overlap = [np.nan] * 29 + [0.005]
    df = pd.DataFrame(
        {
            "xsec_alpha_paper": xs_mature_1,
            "xs_funding_shock_paper": xs_mature_2,
            "xs_funding_vr_paper": xs_young,
            "xs_clv_pressure_paper": xs_zero_overlap,
            "spot_perp_paper": carry_mature,
        },
        index=dates,
    )

    corr, delta = ap.ledoit_wolf_shrink_corr(df, sleeve_names=list(df.columns))
    assert 0.0 <= delta <= 1.0
    # Young 2-day XS sleeve with sample r=-1.0 MUST stay anchored near same_cluster_prior_corr (0.45)!
    assert corr["xsec_alpha_paper"]["xs_funding_vr_paper"] > 0.35
    # Zero/1-day overlap XS sleeve MUST receive same-cluster prior (~0.45), NOT 0.0!
    assert corr["xsec_alpha_paper"]["xs_clv_pressure_paper"] == pytest.approx(0.45, abs=0.05)
    # Cross-cluster young pair anchored near cross_cluster_prior_corr (0.10)
    assert 0.02 <= corr["spot_perp_paper"]["xs_funding_vr_paper"] <= 0.18
    # Mature 30-day strongly correlated pair reflects real empirical data (> 0.65)
    assert corr["xsec_alpha_paper"]["xs_funding_shock_paper"] > 0.65

    # Matrix must be symmetric, unit-diagonal, and strictly Positive Semi-Definite (PSD)
    cols = list(df.columns)
    mat = np.array([[corr[c1][c2] for c2 in cols] for c1 in cols], dtype=float)
    assert np.allclose(mat, mat.T, atol=1e-4)
    assert np.allclose(np.diag(mat), 1.0)
    eigvals = np.linalg.eigvalsh(mat)
    assert float(np.min(eigvals)) > 0.0


def test_p1_3_max_xs_cluster_weight_caps_combined_xs_sleeves_in_optimizer_and_ewma() -> None:
    def _mk_sleeve(ret_val: float, days: int = 20) -> dict[str, Any]:
        return {
            "active": True,
            "equity_usd": 52_000.0,
            "starting_capital_usd": 50_000.0,
            "positions_count": 4,
            "deployed_frac": 0.6,
            "trailing_dd_pct": 0.4,
            "days_tracked": days,
            "returns": [ret_val + (0.0005 if i % 2 == 0 else -0.0003) for i in range(days)],
            "returns_dt_hours": [24.0] * days,
            "daily_returns": {f"2026-11-{i + 1:02d}": ret_val + (0.0005 if i % 2 == 0 else -0.0003) for i in range(days)},
        }

    sleeves: dict[str, dict[str, Any]] = {
        "xsec_alpha_paper": _mk_sleeve(0.0020),
        "xs_funding_shock_paper": _mk_sleeve(0.0018),
        "xs_session_vol_paper": _mk_sleeve(0.0016),
        "xs_clv_pressure_paper": _mk_sleeve(0.0015),
        "xs_funding_vr_paper": _mk_sleeve(0.0014),
        "spot_perp_paper": {**_mk_sleeve(0.0006), "apr_pct": 12.0, "deployed_frac": 0.8},
        "stat_arb_paper": _mk_sleeve(0.0012),
        "tier0_lending_reserve": {"active": True, "apr_pct": 5.5},
        "hlp_savings_reserve": {"active": True, "apr_pct": 10.0},
    }

    # Baseline (max_xs_cluster_weight=0.0): combined XS weight easily exceeds 0.25
    w_uncapped = ap.compute_autopilot_target_weights(
        sleeves,
        cta_active=True,
        cfg=ap.AutopilotConfig(use_ledoit_wolf_shrinkage=True, max_xs_cluster_weight=0.0),
    )
    xs_sum_uncapped = sum(w_uncapped[k] for k in ap.XS_MOMENTUM_CLUSTER_SLEEVES)
    assert xs_sum_uncapped > 0.35

    # With max_xs_cluster_weight=0.25 AND conflicting individual XS floors totaling 0.30 + Tier-0 ceiling:
    cfg_capped = ap.AutopilotConfig(
        use_ledoit_wolf_shrinkage=True,
        max_xs_cluster_weight=0.25,
        min_xsec_alpha_weight=0.10,
        min_xs_funding_shock_weight=0.10,
        min_xs_session_vol_weight=0.10,
        max_tier0_reserve_weight=0.20,
    )
    w_capped = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=cfg_capped)
    xs_sum_capped = sum(w_capped[k] for k in ap.XS_MOMENTUM_CLUSTER_SLEEVES)
    assert xs_sum_capped <= 0.25 + 1e-9
    assert sum(w_capped.values()) == pytest.approx(1.0, abs=1e-4)

    # Post-EWMA hard caps also enforce max_xs_cluster_weight=0.25
    over_ewma = {
        "xsec_alpha_paper": 0.12,
        "xs_funding_shock_paper": 0.11,
        "xs_session_vol_paper": 0.10,
        "xs_clv_pressure_paper": 0.08,
        "xs_funding_vr_paper": 0.07,
        "spot_perp_paper": 0.25,
        "tier0_lending_reserve": 0.22,
        "crisis_cta": 0.05,
    }
    post_ewma = ap._enforce_post_ewma_hard_caps(
        over_ewma, sleeves, cfg=cfg_capped, internal_hlp_share=0.0
    )
    assert sum(post_ewma.get(k, 0.0) for k in ap.XS_MOMENTUM_CLUSTER_SLEEVES) <= 0.25 + 1e-9
    assert sum(post_ewma.values()) == pytest.approx(1.0, abs=1e-4)

    # CLI wiring check
    cli_mod = _load_script_module("scripts/analytics/run_hl_autopilot_tick.py", "wave7_ap_cli")
    params = inspect.signature(cli_mod.main).parameters
    assert params["max_xs_cluster_weight"].default.default == pytest.approx(0.0)


# =============================================================================================
# P1 #4 — Autopilot Uncertainty-Aware Rebalance Payback Gate
# =============================================================================================


def test_p1_4_uncertainty_adjusted_apr_and_marginal_carry_rules() -> None:
    cfg_uncert = ap.AutopilotConfig(
        enable_uncertainty_adjusted_payback=True,
        payback_uncertainty_z=1.0,
        payback_min_eff_days=14.0,
    )
    sleeves: dict[str, dict[str, Any]] = {
        "xs_funding_vr_paper": {
            "active": True,
            "apr_pct": 25.0,
            "elapsed_days": 2.0,
            "ann_vol_pct": 12.0,
        },
        "xs_session_vol_paper": {
            "active": True,
            "apr_pct": 25.0,
            "elapsed_days": 7.0,
            "ann_vol_pct": 12.0,
        },
        "stat_arb_paper": {
            "active": True,
            "apr_pct": 25.0,
            "elapsed_days": 60.0,
            "ann_vol_pct": 10.0,
        },
        "hip3_paper": {
            "active": True,
            "apr_pct": 2.0,  # below Tier-0 (5.0%)
            "elapsed_days": 2.0,
            "ann_vol_pct": 8.0,
        },
        "tier0_lending_reserve": {"active": True, "apr_pct": 5.0},
    }

    # 1. Young noisy 2-day sleeve loses its speculative excess over Tier-0 (LCB drops to 5.0%)
    lcb_young, diag_young = ap.compute_uncertainty_adjusted_apr_pct(
        "xs_funding_vr_paper", 25.0, sleeves, cfg=cfg_uncert, tier0_apr_pct=5.0
    )
    assert lcb_young == pytest.approx(5.0)
    assert diag_young["penalty_apr_pct"] == pytest.approx(20.0)

    # 2. Mid-age 7-day sleeve is moderately discounted
    lcb_mid, _ = ap.compute_uncertainty_adjusted_apr_pct(
        "xs_session_vol_paper", 25.0, sleeves, cfg=cfg_uncert, tier0_apr_pct=5.0
    )
    assert 5.0 < lcb_mid < 16.0

    # 3. Mature 60-day sleeve barely moves (< 1.0% APR shift)
    lcb_mature, diag_mature = ap.compute_uncertainty_adjusted_apr_pct(
        "stat_arb_paper", 25.0, sleeves, cfg=cfg_uncert, tier0_apr_pct=5.0
    )
    assert lcb_mature > 24.0
    assert diag_mature["penalty_apr_pct"] < 1.0

    # 4. Below-Tier-0 sleeve is NEVER lifted up to Tier-0
    lcb_under, _ = ap.compute_uncertainty_adjusted_apr_pct(
        "hip3_paper", 2.0, sleeves, cfg=cfg_uncert, tier0_apr_pct=5.0
    )
    assert lcb_under == pytest.approx(2.0)

    # 5. Tier-0 reserve parking is NEVER penalized
    lcb_t0, diag_t0 = ap.compute_uncertainty_adjusted_apr_pct(
        "tier0_lending_reserve", 5.0, sleeves, cfg=cfg_uncert, tier0_apr_pct=5.0
    )
    assert lcb_t0 == pytest.approx(5.0) and diag_t0["penalty_apr_pct"] == 0.0

    # 6. Marginal carry: increasing young 2-day sleeve from Tier-0 yields $0 adjusted carry uplift
    delta_inc_young, diag_inc = ap.compute_rebalance_expected_daily_carry_usd(
        {"tier0_lending_reserve": 0.90, "xs_funding_vr_paper": 0.10},
        {"tier0_lending_reserve": 0.80, "xs_funding_vr_paper": 0.20},
        sleeves,
        gross_equity_usd=250_000.0,
        cfg=cfg_uncert,
        tier0_apr_pct=5.0,
    )
    assert diag_inc["point_delta_daily_usd"] > 10.0
    assert delta_inc_young == pytest.approx(0.0, abs=1e-6)

    # 7. Risk-reducing move (unwinding underperforming young hip3_paper -> Tier-0) is NEVER penalized!
    delta_derisk, diag_derisk = ap.compute_rebalance_expected_daily_carry_usd(
        {"tier0_lending_reserve": 0.80, "hip3_paper": 0.20},
        {"tier0_lending_reserve": 0.95, "hip3_paper": 0.05},
        sleeves,
        gross_equity_usd=250_000.0,
        cfg=cfg_uncert,
        tier0_apr_pct=5.0,
    )
    assert round(delta_derisk, 4) == pytest.approx(diag_derisk["point_delta_daily_usd"], abs=1e-6)
    assert delta_derisk > 0.0
    assert diag_derisk["increased_sleeve_adjustments"] == {}

    # 8. Mature sleeve increase retains nearly full point carry uplift
    delta_mature, diag_mat = ap.compute_rebalance_expected_daily_carry_usd(
        {"tier0_lending_reserve": 0.90, "stat_arb_paper": 0.10},
        {"tier0_lending_reserve": 0.80, "stat_arb_paper": 0.20},
        sleeves,
        gross_equity_usd=250_000.0,
        cfg=cfg_uncert,
        tier0_apr_pct=5.0,
    )
    assert delta_mature > 0.95 * diag_mat["point_delta_daily_usd"]


def test_p1_4_autopilot_tick_payback_gate_blocks_young_noisy_and_allows_mature(tmp_path: Path) -> None:
    def _run_scenario(*, obs_days: int, enable_uncertainty: bool) -> dict[str, Any]:
        run_root = tmp_path / f"d{obs_days}_u{int(enable_uncertainty)}"
        run_root.mkdir(parents=True, exist_ok=True)
        now_ms = T0 + 60 * DAY
        # Seed a single XS sleeve (xs_funding_vr_paper) with explicit high point APR (~28%) and 12% vol
        xs_dir = run_root / "hl_xs_funding_vr_paper"
        xs_dir.mkdir(parents=True, exist_ok=True)
        # Generate 4h ticks spanning obs_days with realistic ~12% annualized vol and strong positive drift
        step_h = 4 if obs_days <= 5 else 24
        n_steps = max(6, int((obs_days * 24) // step_h))
        eq = 50_000.0
        tick_rows = []
        for idx in range(n_steps + 1):
            t_i = now_ms - (n_steps - idx) * step_h * HOUR
            if idx > 0:
                # ~+30% annualized drift + ~12.5% annualized vol oscillation
                drift_step = 0.30 * (step_h / 8760.0)
                vol_step = 0.125 * ((step_h / 8760.0) ** 0.5)
                r = drift_step + (vol_step if idx % 2 == 0 else -vol_step)
                eq *= 1.0 + r
            tick_rows.append({"ts_ms": t_i, "equity_usd": round(eq, 2)})
        pd.DataFrame(tick_rows).to_parquet(xs_dir / "ticks.parquet", index=False)
        (xs_dir / "state.json").write_text(
            json.dumps(
                {
                    "equity_usd": round(eq, 2),
                    "starting_capital_usd": 50_000.0,
                    "positions": {"BTC": {"notional_usd": 15_000.0}, "ETH": {"notional_usd": 15_000.0}},
                    "margin_locked_usd": round(eq * 0.60, 2),
                    "gross_notional_usd": round(eq * 1.50, 2),
                    "gross_leverage": 1.5,
                    "swept_treasury_usd": round(eq * 0.30, 2),
                    "reserve_apr_pct": 5.0,
                }
            ),
            encoding="utf-8",
        )
        # Seed Autopilot state already holding 95% Tier-0 and 5% xs_funding_vr_paper, 72h past last rebalance
        ap_dir = run_root / "hl_autopilot"
        ap_dir.mkdir(parents=True, exist_ok=True)
        prev_ms = now_ms - 72 * HOUR
        (ap_dir / "state.json").write_text(
            json.dumps(
                {
                    "starting_capital_usd": 250_000.0,
                    "gross_equity_usd": 250_000.0,
                    "net_equity_usd": 250_000.0,
                    "gross_share_price": 1.0,
                    "net_share_price": 1.0,
                    "hwm_net_share_price": 1.0,
                    "last_tick_ms": prev_ms,
                    "last_rebalance_ms": prev_ms,
                    "rebalances_count": 1,
                    "sleeve_allocations_usd": {
                        "tier0_lending_reserve": 237_500.0,
                        "xs_funding_vr_paper": 12_500.0,
                        "hlp_savings_reserve": 0.0,
                        "crisis_cta": 0.0,
                    },
                    "actual_weights": {
                        "tier0_lending_reserve": 0.95,
                        "xs_funding_vr_paper": 0.05,
                        "hlp_savings_reserve": 0.0,
                        "crisis_cta": 0.0,
                    },
                    "target_weights": {
                        "tier0_lending_reserve": 0.95,
                        "xs_funding_vr_paper": 0.05,
                        "hlp_savings_reserve": 0.0,
                        "crisis_cta": 0.0,
                    },
                    "last_sleeve_equities": {"xs_funding_vr_paper": round(eq, 2)},
                    "last_sleeve_deployed_fracs": {"xs_funding_vr_paper": 0.60},
                    "cta_state": {"weights": {}, "last_closes": {}},
                }
            ),
            encoding="utf-8",
        )
        cfg = ap.AutopilotConfig(
            max_directional_weight=0.0,
            min_rebalance_interval_hours=24.0,
            rebalance_deadband_pct=3.0,
            target_weight_ewma_alpha=1.0,
            rebalance_cost_bps=1.0,  # on 1.5x gross notional; keeps the gate between the two APR estimates
            max_rebalance_payback_days=2.8,
            min_rebalance_gain_to_cost_ratio=2.0,
            max_hlp_reserve_weight=0.0,
            target_hlp_reserve_weight=0.0,
            enable_uncertainty_adjusted_payback=enable_uncertainty,
            payback_uncertainty_z=1.0,
            payback_min_eff_days=14.0,
            default_tier0_lending_apr_pct=5.0,
            min_xs_funding_vr_weight=0.25,
        )
        flat_closes = {c: [100.0] * 45 for c in ap.CTA_UNIVERSE}
        with httpx.Client(transport=httpx.MockTransport(lambda _req: httpx.Response(200, json=[]))) as client:
            return ap.run_autopilot_tick(
                client,
                data_root=run_root,
                state_dir=ap_dir,
                cfg=cfg,
                now_ms=now_ms,
                daily_closes=flat_closes,
            )

    # Young 2-day noisy sleeve WITH uncertainty payback -> BLOCKED by payback gate!
    res_young_blocked = _run_scenario(obs_days=2, enable_uncertainty=True)
    rt_yb = res_young_blocked["state"]["risk_telemetry"]
    assert rt_yb["uncertainty_adjusted_payback_active"] is True
    assert rt_yb["rebalance_payback_ok"] is False
    assert rt_yb["rebalance_skip_reason"] == "payback_hurdle_failed"
    assert rt_yb["rebalanced_this_tick"] is False
    assert rt_yb["point_delta_expected_daily_net_carry_usd"] > rt_yb["delta_expected_daily_net_carry_usd"]

    # Same 2-day sleeve WITHOUT uncertainty payback (dataclass default False) -> legacy behavior passes!
    res_young_legacy = _run_scenario(obs_days=2, enable_uncertainty=False)
    assert res_young_legacy["state"]["risk_telemetry"]["rebalanced_this_tick"] is True

    # Mature 45-day sleeve WITH uncertainty payback -> passes and rebalances cleanly!
    res_mature_ok = _run_scenario(obs_days=45, enable_uncertainty=True)
    rt_m = res_mature_ok["state"]["risk_telemetry"]
    assert rt_m["rebalance_payback_ok"] is True
    assert rt_m["rebalanced_this_tick"] is True

    # Verify dataclass default is False while CLI flag defaults to True
    assert ap.AutopilotConfig().enable_uncertainty_adjusted_payback is False
    cli_mod = _load_script_module("scripts/analytics/run_hl_autopilot_tick.py", "wave7_ap_cli_p4")
    params = inspect.signature(cli_mod.main).parameters
    assert params["enable_uncertainty_adjusted_payback"].default.default is True
    assert params["payback_uncertainty_z"].default.default == pytest.approx(1.0)
    assert params["payback_min_eff_days"].default.default == pytest.approx(14.0)


def test_wave7_scheduler_wires_listing_short_and_autopilot_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typer.testing import CliRunner

    from hl_quant import scheduler as sched

    jobs = {j.name: j for j in sched.build_job_specs()}
    ap_cmd = jobs["autopilot_allocator"].build_command(ROOT, tmp_path, False)
    assert "--max-xs-cluster-weight" in ap_cmd and "0.25" in ap_cmd
    assert "--uncertainty-adjusted-payback" in ap_cmd

    ls_cmd = jobs["listing_short_paper"].build_command(ROOT, tmp_path, False)
    assert "--use-intrahour-high-stop" in ls_cmd
    assert "--stop-slippage-bps" in ls_cmd and "50.0" in ls_cmd
    assert "--intrahour-candle-interval" in ls_cmd and "15m" in ls_cmd
    assert "--max-missing-ticks" in ls_cmd and "3" in ls_cmd
    assert "--missing-market-adverse-haircut-pct" in ls_cmd and "10.0" in ls_cmd

    # Roundtrip BOTH HL_LISTING_SHORT_INTRAHOUR_HIGH_STOP=true and =false through the real Typer CLI!
    cli_mod = _load_script_module("scripts/analytics/run_hl_listing_short_paper_tick.py", "wave7_lsp_cli_sched")
    captured_cfgs: list[lsp.ListingShortConfig] = []

    def _fake_tick(_client: Any, *, cfg: lsp.ListingShortConfig, **_kw: Any) -> dict[str, Any]:
        captured_cfgs.append(cfg)
        return {"skipped": True, "summary": {}}

    monkeypatch.setattr(cli_mod.lsp, "run_listing_short_paper_tick", _fake_tick)
    runner = CliRunner()

    for env_val, expected_flag, expected_bool in (
        ("true", "--use-intrahour-high-stop", True),
        ("false", "--no-intrahour-high-stop", False),
    ):
        monkeypatch.setenv("HL_LISTING_SHORT_INTRAHOUR_HIGH_STOP", env_val)
        cmd = jobs["listing_short_paper"].build_command(ROOT, tmp_path, False)
        assert expected_flag in cmd
        assert "--no-use-intrahour-high-stop" not in cmd
        res = runner.invoke(cli_mod.app, cmd[2:])
        assert res.exit_code == 0, res.output
        assert captured_cfgs[-1].use_intrahour_high_stop is expected_bool


def test_p0_1_failed_or_empty_candle_fetch_retains_stop_check_watermark(tmp_path: Path) -> None:
    """If candle retrieval fails or returns empty, last_stop_checked_ms stays pinned so the next tick catches missed squeezes."""
    hl = _Wave7FakeHL()
    cfg = lsp.ListingShortConfig(starting_capital_usd=100_000.0, stop_loss_frac=1.0, stop_slippage_bps=50.0)
    calls: list[tuple[str, int, int]] = []
    mode = {"behavior": "raise"}

    def _flaky_fetcher(coin: str, start_ms: int, end_ms: int) -> list[dict[str, Any]]:
        calls.append((coin, start_ms, end_ms))
        if mode["behavior"] == "raise":
            raise RuntimeError("upstream candleSnapshot timeout")
        if mode["behavior"] == "empty":
            return []
        # Recovered on tick 3: squeeze happened during tick 1's window [entry_ms + 20m], then retraced!
        return [
            _bar(start_ms + 15 * MINUTE, 1.10, 2.50, 1.05, 1.20),
            _bar(end_ms - 15 * MINUTE, 1.15, 1.25, 1.10, 1.15),
        ]

    with httpx.Client(transport=httpx.MockTransport(hl.handler)) as client:
        entry_ms = _open_listing_short_position(hl, client, tmp_path, cfg, entry_px=1.0)
        # Tick 1: upstream timeout -> last_active_tick_ms advances, last_stop_checked_ms stays at entry_ms!
        hl.marks["NEW"] = 1.15
        r1 = lsp.run_listing_short_paper_tick(
            client, state_dir=tmp_path, cfg=cfg, now_ms=entry_ms + HOUR, candle_fetcher=_flaky_fetcher
        )
        assert r1["summary"]["open_positions"] == 1
        st1 = json.loads((tmp_path / "state.json").read_text())
        assert st1["positions"]["NEW"]["last_active_tick_ms"] == entry_ms + HOUR
        assert st1["positions"]["NEW"]["last_stop_checked_ms"] == entry_ms

        # Tick 2: upstream returns empty list -> watermark STILL stays pinned at entry_ms!
        mode["behavior"] = "empty"
        r2 = lsp.run_listing_short_paper_tick(
            client, state_dir=tmp_path, cfg=cfg, now_ms=entry_ms + 2 * HOUR, candle_fetcher=_flaky_fetcher
        )
        assert r2["summary"]["open_positions"] == 1
        assert calls[-1] == ("NEW", entry_ms, entry_ms + 2 * HOUR)
        st2 = json.loads((tmp_path / "state.json").read_text())
        assert st2["positions"]["NEW"]["last_active_tick_ms"] == entry_ms + 2 * HOUR
        assert st2["positions"]["NEW"]["last_stop_checked_ms"] == entry_ms

        # Tick 3: upstream recovers -> queries back to entry_ms and catches the missed tick-1 squeeze!
        mode["behavior"] = "recover"
        r3 = lsp.run_listing_short_paper_tick(
            client, state_dir=tmp_path, cfg=cfg, now_ms=entry_ms + 3 * HOUR, candle_fetcher=_flaky_fetcher
        )
        assert calls[-1] == ("NEW", entry_ms, entry_ms + 3 * HOUR)
        assert r3["summary"]["open_positions"] == 0
        assert r3["closed_trades"][0]["exit_reason"] == "catastrophe_stop"
        assert r3["closed_trades"][0]["stop_triggered_by"] == "intrahour_high"
        assert r3["closed_trades"][0]["max_intrahour_high_px"] == pytest.approx(2.50)


def test_p0_1_unaligned_entry_candle_checks_post_entry_1m_bridge_without_pre_entry_leak(tmp_path: Path) -> None:
    """An entry at :38 UTC with 15m interval bridges [:38..:45) with 1m bars and ignores pre-entry :35 spikes."""
    entry_offset = 38 * MINUTE
    entry_ts = T0 + 2 * DAY + HOUR + entry_offset  # XX:38:00 UTC (inside :30..:45 15m candle)
    next_15m = T0 + 2 * DAY + HOUR + 45 * MINUTE  # XX:45:00 UTC

    class _SplitIntervalHL(_Wave7FakeHL):
        def __init__(self) -> None:
            super().__init__()
            self.bars_1m: list[dict[str, Any]] = []
            self.bars_15m: list[dict[str, Any]] = []

        def handler(self, req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content)
            if body["type"] == "candleSnapshot" and body["req"]["interval"] in ("1m", "15m"):
                self.candle_requests.append(body["req"])
                iv = body["req"]["interval"]
                src = self.bars_1m if iv == "1m" else self.bars_15m
                st_t = int(body["req"]["startTime"])
                en_t = int(body["req"]["endTime"])
                rows = [b for b in src if int(b["T"]) >= st_t and int(b["t"]) <= en_t]
                return httpx.Response(200, json=rows)
            return super().handler(req)

    cfg = lsp.ListingShortConfig(
        starting_capital_usd=100_000.0,
        stop_loss_frac=1.0,
        stop_slippage_bps=50.0,
        intrahour_candle_interval="15m",
    )

    # Case A: Pre-entry spike at :35 inside :30..:45 15m bar MUST NOT trigger; calm :38..:45 1m bars stay open
    hl_a = _SplitIntervalHL()
    dir_a = tmp_path / "pre_entry_only"
    with httpx.Client(transport=httpx.MockTransport(hl_a.handler)) as client:
        lsp.run_listing_short_paper_tick(client, state_dir=dir_a, cfg=cfg, now_ms=T0 - DAY)
        hl_a.universe.append({"name": "NEW"})
        hl_a.marks["NEW"] = 1.0
        hl_a.daily["NEW"] = [_daily_candle(T0, 1.0, 15e6), _daily_candle(T0 + DAY, 1.0, 15e6)]
        lsp.run_listing_short_paper_tick(client, state_dir=dir_a, cfg=cfg, now_ms=T0 + HOUR)
        r_open = lsp.run_listing_short_paper_tick(client, state_dir=dir_a, cfg=cfg, now_ms=entry_ts)
        assert r_open["summary"]["open_positions"] == 1

        hl_a.bars_1m = [
            _bar(entry_ts - 3 * MINUTE, 1.0, 3.50, 0.95, 1.0, span_ms=MINUTE),  # :35 pre-entry spike!
            _bar(entry_ts + 0 * MINUTE, 1.0, 1.10, 0.98, 1.05, span_ms=MINUTE),  # :38 post-entry calm
            _bar(entry_ts + 2 * MINUTE, 1.05, 1.15, 1.00, 1.08, span_ms=MINUTE),  # :40 post-entry calm
        ]
        hl_a.bars_15m = [
            _bar(next_15m - 15 * MINUTE, 1.0, 3.50, 0.95, 1.05, span_ms=15 * MINUTE),  # :30..:45 pre-entry wick
            _bar(next_15m, 1.05, 1.20, 1.00, 1.10, span_ms=15 * MINUTE),
            _bar(next_15m + 45 * MINUTE, 1.10, 1.15, 1.05, 1.10, span_ms=15 * MINUTE),
        ]
        hl_a.candle_requests.clear()
        hl_a.marks["NEW"] = 1.10
        r_calm = lsp.run_listing_short_paper_tick(client, state_dir=dir_a, cfg=cfg, now_ms=entry_ts + HOUR)
        assert r_calm["summary"]["open_positions"] == 1
        assert [r["interval"] for r in hl_a.candle_requests] == ["1m", "15m"]
        assert hl_a.candle_requests[0]["startTime"] == entry_ts
        assert hl_a.candle_requests[0]["endTime"] == next_15m - 1
        assert hl_a.candle_requests[1]["startTime"] == next_15m

    # Case B: Post-entry squeeze at :40 inside :38..:45 bridge MUST trigger even if :45..:38 retraces!
    hl_b = _SplitIntervalHL()
    dir_b = tmp_path / "post_entry_squeeze"
    with httpx.Client(transport=httpx.MockTransport(hl_b.handler)) as client:
        lsp.run_listing_short_paper_tick(client, state_dir=dir_b, cfg=cfg, now_ms=T0 - DAY)
        hl_b.universe.append({"name": "NEW"})
        hl_b.marks["NEW"] = 1.0
        hl_b.daily["NEW"] = [_daily_candle(T0, 1.0, 15e6), _daily_candle(T0 + DAY, 1.0, 15e6)]
        lsp.run_listing_short_paper_tick(client, state_dir=dir_b, cfg=cfg, now_ms=T0 + HOUR)
        lsp.run_listing_short_paper_tick(client, state_dir=dir_b, cfg=cfg, now_ms=entry_ts)

        hl_b.bars_1m = [
            _bar(entry_ts + 0 * MINUTE, 1.0, 1.15, 0.98, 1.10, span_ms=MINUTE),  # :38
            _bar(entry_ts + 2 * MINUTE, 1.50, 2.65, 1.45, 1.60, span_ms=MINUTE),  # :40 post-entry squeeze!
            _bar(entry_ts + 5 * MINUTE, 1.20, 1.25, 1.05, 1.10, span_ms=MINUTE),  # :43 retraced
        ]
        hl_b.bars_15m = [
            _bar(next_15m, 1.10, 1.20, 1.02, 1.08, span_ms=15 * MINUTE),
            _bar(next_15m + 45 * MINUTE, 1.08, 1.12, 1.00, 1.05, span_ms=15 * MINUTE),
        ]
        hl_b.marks["NEW"] = 1.05
        r_stop = lsp.run_listing_short_paper_tick(client, state_dir=dir_b, cfg=cfg, now_ms=entry_ts + HOUR)
        assert r_stop["summary"]["open_positions"] == 0
        assert r_stop["closed_trades"][0]["exit_reason"] == "catastrophe_stop"
        assert r_stop["closed_trades"][0]["stop_triggered_by"] == "intrahour_high"
        assert r_stop["closed_trades"][0]["max_intrahour_high_px"] == pytest.approx(2.65)


def test_p1_3_xs_cluster_cap_does_not_dilute_non_xs_sleeves_when_individual_and_cluster_caps_coincide() -> None:
    """Reproduces exact Codex finding: individual cap + XS cluster cap must yield exact 25% XS + 40% Cross-DEX (zero dilution)."""
    def _mk_active() -> dict[str, Any]:
        return {
            "active": True,
            "equity_usd": 50_000.0,
            "starting_capital_usd": 50_000.0,
            "positions_count": 4,
            "deployed_frac": 0.6,
            "trailing_dd_pct": 0.0,
            "realized_net_apr_pct": 12.0,
            "observation_days": 20.0,
            "tick_returns": [],
            "tick_returns_dt_h": [],
            "leverage": 1.0,
        }

    sleeves = {
        "xsec_alpha_paper": _mk_active(),
        "xs_funding_shock_paper": _mk_active(),
        "cross_dex_paper": _mk_active(),
    }
    cfg = ap.AutopilotConfig(
        max_xs_cluster_weight=0.25,
        min_tier0_reserve_weight=0.0,
        max_hlp_reserve_weight=0.0,
        target_hlp_reserve_weight=0.0,
        max_yield_stack_weight=0.0,
    )
    weights = ap.compute_autopilot_target_weights(
        sleeves,
        cta_active=False,
        cfg=cfg,
    )
    xs_sum = weights["xsec_alpha_paper"] + weights["xs_funding_shock_paper"]
    assert xs_sum == pytest.approx(0.25, abs=1e-4)
    assert weights["cross_dex_paper"] == pytest.approx(0.40, abs=1e-4)
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-4)
    assert weights["xsec_alpha_paper"] <= cfg.max_xsec_alpha_weight + 1e-4
    assert weights["xs_funding_shock_paper"] <= cfg.max_xs_funding_shock_weight + 1e-4

    # Asymmetric individual cap case: one XS sleeve has 0.10 individual cap while cluster cap is 0.25
    cfg_asym = ap.AutopilotConfig(
        max_xs_cluster_weight=0.25,
        max_xsec_alpha_weight=0.10,
        max_xs_funding_shock_weight=0.20,
        min_tier0_reserve_weight=0.0,
        max_hlp_reserve_weight=0.0,
        target_hlp_reserve_weight=0.0,
        max_yield_stack_weight=0.0,
    )
    w_asym = ap.compute_autopilot_target_weights(
        sleeves,
        cta_active=False,
        cfg=cfg_asym,
    )
    assert w_asym["xsec_alpha_paper"] <= 0.10 + 1e-4
    assert w_asym["xs_funding_shock_paper"] <= 0.20 + 1e-4
    assert w_asym["xsec_alpha_paper"] + w_asym["xs_funding_shock_paper"] == pytest.approx(0.25, abs=1e-4)
    assert w_asym["cross_dex_paper"] == pytest.approx(0.40, abs=1e-4)
    assert sum(w_asym.values()) == pytest.approx(1.0, abs=1e-4)


def test_p1_3_xs_cluster_cap_breach_triggers_scoped_remediation_bypassing_payback_gate(tmp_path: Path) -> None:
    """An existing portfolio above max_xs_cluster_weight must trigger xs_cluster_cap remediation even when trimming profitable XS sleeves fails carry payback."""
    now_ms = T0 + 10 * DAY
    run_root = tmp_path / "xs_breach"
    ap_dir = run_root / "hl_autopilot"
    ap_dir.mkdir(parents=True, exist_ok=True)

    # Seed two profitable XS sleeves (each 25% APR >> 5% Tier-0)
    for folder, sid in (
        ("hl_xsec_alpha_paper", "xsec_alpha_paper"),
        ("hl_xs_funding_shock_paper", "xs_funding_shock_paper"),
    ):
        s_dir = run_root / folder
        s_dir.mkdir(parents=True, exist_ok=True)
        rows = [
            {"ts_ms": now_ms - (30 - i) * DAY, "equity_usd": 50_000.0 * ((1.0007) ** i)}
            for i in range(31)
        ]
        pd.DataFrame(rows).to_parquet(s_dir / "ticks.parquet", index=False)
        (s_dir / "state.json").write_text(
            json.dumps(
                {
                    "strategy_id": sid,
                    "starting_capital_usd": 50_000.0,
                    "equity_usd": rows[-1]["equity_usd"],
                    "gross_notional_usd": 35_000.0,
                    "positions": {"BTC": {"notional_usd": 10_000.0}},
                    "last_tick_ms": now_ms - HOUR,
                }
            ),
            encoding="utf-8",
        )

    # Existing Autopilot state holds 50% combined XS (25% + 25% > 25% cluster cap!)
    prior_weights = {
        "xsec_alpha_paper": 0.25,
        "xs_funding_shock_paper": 0.25,
        "tier0_lending_reserve": 0.50,
    }
    (ap_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "gross_equity_usd": 100_000.0,
                "net_equity_usd": 100_000.0,
                "actual_weights": prior_weights,
                "target_weights": prior_weights,
                "last_target_weights": prior_weights,
                "last_post_rebal_weights": prior_weights,
                "sleeve_allocations_usd": {
                    "xsec_alpha_paper": 25_000.0,
                    "xs_funding_shock_paper": 25_000.0,
                    "tier0_lending_reserve": 50_000.0,
                },
                "last_tick_ms": now_ms - HOUR,
                "last_rebalance_ms": now_ms - 48 * HOUR,
                "sleeve_last_equity": {
                    "xsec_alpha_paper": 50_000.0 * ((1.0007) ** 30),
                    "xs_funding_shock_paper": 50_000.0 * ((1.0007) ** 30),
                },
            }
        ),
        encoding="utf-8",
    )

    cfg = ap.AutopilotConfig(
        max_xs_cluster_weight=0.25,
        enable_scoped_cap_remediation=True,
        min_rebalance_gain_to_cost_ratio=2.0,
        max_hlp_reserve_weight=0.0,
        target_hlp_reserve_weight=0.0,
        max_yield_stack_weight=0.0,
        default_tier0_lending_apr_pct=5.0,
    )
    flat_closes = {c: [100.0] * 45 for c in ap.CTA_UNIVERSE}
    with httpx.Client(transport=httpx.MockTransport(lambda _req: httpx.Response(200, json=[]))) as client:
        res = ap.run_autopilot_tick(
            client,
            data_root=run_root,
            state_dir=ap_dir,
            cfg=cfg,
            now_ms=now_ms,
            daily_closes=flat_closes,
        )
    st = res["state"]
    rt = st["risk_telemetry"]
    assert "xs_cluster_cap" in rt["emergency_breach_triggers"]
    assert rt["rebalanced_this_tick"] is True
    aw = st["actual_weights"]
    xs_after = aw.get("xsec_alpha_paper", 0.0) + aw.get("xs_funding_shock_paper", 0.0)
    assert xs_after <= 0.25 + 1e-4


def test_p0_1_intrahour_stop_aligns_exit_time_btc_hedge_and_funding(tmp_path: Path) -> None:
    """An intrahour stop at 10:45 discovered at 11:38 must close BTC hedge at 10:45 price and exclude 11:00 funding."""
    hl = _Wave7FakeHL()
    cfg = lsp.ListingShortConfig(starting_capital_usd=100_000.0, stop_loss_frac=1.0, stop_slippage_bps=50.0)
    with httpx.Client(transport=httpx.MockTransport(hl.handler)) as client:
        entry_ms = _open_listing_short_position(hl, client, tmp_path, cfg, entry_px=1.0)
        # Entry was at T0 + 2d + 01:00; stop triggers at +45m (01:45), tick arrives at +98m (02:38)
        stop_ts = entry_ms + 45 * MINUTE
        tick_ts = entry_ms + 98 * MINUTE
        post_stop_funding_ts = entry_ms + HOUR  # 02:00 funding occurs AFTER 01:45 stop!

        # 02:00 funding settlement on NEW and BTC (must NOT be accrued to the position stopped at 01:45!)
        hl.funding["NEW"] = [{"time": post_stop_funding_ts, "fundingRate": "0.05"}]
        hl.funding["BTC"] = [{"time": post_stop_funding_ts, "fundingRate": "0.02"}]

        # Live marks at 02:38: NEW retraced to $1.10, BTC dropped to $46,000 (whereas BTC was $52,000 at 01:45!)
        hl.marks["NEW"] = 1.10
        hl.marks["BTC"] = 46_000.0
        candles = {
            "NEW": [
                _bar(entry_ms + 15 * MINUTE, 1.05, 1.30, 1.00, 1.20),
                _bar(stop_ts, 1.80, 2.50, 1.50, 1.60),  # stop triggered at 01:45!
                _bar(entry_ms + 75 * MINUTE, 1.20, 1.25, 1.05, 1.10),
            ],
            "BTC": [
                _bar(stop_ts, 52_000.0, 52_200.0, 51_900.0, 52_100.0),  # BTC was $52,000 at 01:45!
                _bar(entry_ms + 75 * MINUTE, 46_500.0, 46_600.0, 46_000.0, 46_000.0),
            ],
        }
        r_stop = lsp.run_listing_short_paper_tick(
            client,
            state_dir=tmp_path,
            cfg=cfg,
            now_ms=tick_ts,
            candle_highs_by_coin=candles,
        )

    assert r_stop["summary"]["open_positions"] == 0
    tr = r_stop["closed_trades"][0]
    assert tr["exit_reason"] == "catastrophe_stop"
    assert tr["exit_ms"] == stop_ts
    assert tr["btc_exit_px"] == pytest.approx(52_000.0)
    assert tr["funding_usd"] == pytest.approx(0.0, abs=1e-6)
    # Short leg loss: 10,000 * (1.0 - 2.01) = -$10,100; BTC long hedge gain: 0.3 * (52,000 - 50,000) = +$600 -> -$9,500
    assert tr["price_pnl_usd"] == pytest.approx(-9_500.0, abs=1.0)


def test_p0_1_minute_replay_identifies_hourly_close_at_59_minute_boundary() -> None:
    """Codex P2: 10:59 minute bar closing at 210 (T+1 == 11:00) followed by 11:00 bar closing at 190 is NOT missed by hourly close."""
    entry_ms = T0 + 2 * DAY + 10 * HOUR
    candles = [
        _bar(entry_ms + 59 * MINUTE, 195.0, 215.0, 195.0, 210.0, span_ms=MINUTE),  # 10:59..10:59:59.999 -> hourly close = 210 >= 200!
        _bar(entry_ms + 60 * MINUTE, 210.0, 210.0, 185.0, 190.0, span_ms=MINUTE),  # 11:00..11:00:59.999 -> first minute of next hour
    ]
    rep = lsp.simulate_listing_short_minute_stop_replay(
        entry_px=100.0,
        entry_ms=entry_ms,
        candles=candles,
        notional_usd=10_000.0,
        btc_entry_px=50_000.0,
    )
    assert rep["exit_reason"] == "catastrophe_stop"
    assert rep["missed_by_hourly_close_check"] is False

    # Conversely, a mid-hour wick at 10:20 that retraces to 190 by 10:59 IS missed by hourly close!
    candles_wick = [
        _bar(entry_ms + 20 * MINUTE, 180.0, 240.0, 175.0, 220.0, span_ms=MINUTE),
        _bar(entry_ms + 59 * MINUTE, 195.0, 198.0, 188.0, 190.0, span_ms=MINUTE),
        _bar(entry_ms + 60 * MINUTE, 190.0, 192.0, 185.0, 188.0, span_ms=MINUTE),
    ]
    rep_wick = lsp.simulate_listing_short_minute_stop_replay(
        entry_px=100.0,
        entry_ms=entry_ms,
        candles=candles_wick,
        notional_usd=10_000.0,
        btc_entry_px=50_000.0,
    )
    assert rep_wick["exit_reason"] == "catastrophe_stop"
    assert rep_wick["missed_by_hourly_close_check"] is True


def test_p1_3_xs_cap_remediation_exempt_from_step_and_unwind_limits_on_normal_rebalance(
    tmp_path: Path,
) -> None:
    """Codex P2: when normal_rebal_due passes cooldown & payback, XS cluster cap reduction must bypass step/unwind clamps."""
    now_ms = T0 + 10 * DAY
    run_root = tmp_path / "xs_normal_rebal"
    ap_dir = run_root / "hl_autopilot"
    ap_dir.mkdir(parents=True, exist_ok=True)

    # Seed two XS sleeves (low APR so rotating to Tier-0 passes carry payback!)
    for folder, sid in (
        ("hl_xsec_alpha_paper", "xsec_alpha_paper"),
        ("hl_xs_funding_shock_paper", "xs_funding_shock_paper"),
    ):
        s_dir = run_root / folder
        s_dir.mkdir(parents=True, exist_ok=True)
        rows = [
            {"ts_ms": now_ms - (30 - i) * DAY, "equity_usd": 50_000.0}
            for i in range(31)
        ]
        pd.DataFrame(rows).to_parquet(s_dir / "ticks.parquet", index=False)
        (s_dir / "state.json").write_text(
            json.dumps(
                {
                    "strategy_id": sid,
                    "starting_capital_usd": 50_000.0,
                    "equity_usd": 50_000.0,
                    "gross_notional_usd": 35_000.0,
                    "positions": {"BTC": {"notional_usd": 10_000.0}},
                    "last_tick_ms": now_ms - HOUR,
                }
            ),
            encoding="utf-8",
        )

    # Existing portfolio holds 50% combined XS (25% + 25% > 25% cap)
    prior_weights = {
        "xsec_alpha_paper": 0.25,
        "xs_funding_shock_paper": 0.25,
        "tier0_lending_reserve": 0.50,
    }
    (ap_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "gross_equity_usd": 100_000.0,
                "net_equity_usd": 100_000.0,
                "actual_weights": prior_weights,
                "target_weights": prior_weights,
                "last_target_weights": prior_weights,
                "last_post_rebal_weights": prior_weights,
                "sleeve_allocations_usd": {
                    "xsec_alpha_paper": 25_000.0,
                    "xs_funding_shock_paper": 25_000.0,
                    "tier0_lending_reserve": 50_000.0,
                },
                "last_tick_ms": now_ms - HOUR,
                "last_rebalance_ms": now_ms - 48 * HOUR,
            }
        ),
        encoding="utf-8",
    )

    cfg = ap.AutopilotConfig(
        max_xs_cluster_weight=0.25,
        max_rebalance_step_weight=0.06,
        max_single_step_unwind_frac=0.50,
        target_weight_ewma_alpha=1.0,
        enable_scoped_cap_remediation=True,
        max_hlp_reserve_weight=0.0,
        target_hlp_reserve_weight=0.0,
        max_yield_stack_weight=0.0,
        default_tier0_lending_apr_pct=8.0,
    )
    flat_closes = {c: [100.0] * 45 for c in ap.CTA_UNIVERSE}
    with httpx.Client(transport=httpx.MockTransport(lambda _req: httpx.Response(200, json=[]))) as client:
        res = ap.run_autopilot_tick(
            client,
            data_root=run_root,
            state_dir=ap_dir,
            cfg=cfg,
            now_ms=now_ms,
            daily_closes=flat_closes,
        )
    w_out = res["state"]["actual_weights"]
    combined_xs = w_out.get("xsec_alpha_paper", 0.0) + w_out.get("xs_funding_shock_paper", 0.0)
    assert combined_xs <= 0.25 + 1e-4
