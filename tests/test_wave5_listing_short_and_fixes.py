"""Wave 5: New-Listing Short paper sleeve + three accounting fixes found by the strategy hunt.

1. ``listing_short_paper``: causal day-0..1 volume gate, BTC-beta hedge, funding signs,
   catastrophe stop, idempotent clock and scheduler/API/metrics registration.
2. HLP delta-hedge funding drag is signed per hedge side from live funding (was a flat 10% cost).
3. USDT0 "equilibrium" discount comes from the live global USDC/USDT rate (was a 10 bps constant).
4. Spot+Perp reverse carry (borrowed spot short) is off by default in the paper CLI.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import httpx
import pandas as pd
import pytest

from hl_quant import hl_hlp_delta_hedge as hdh
from hl_quant import hl_hyperevm_defi as evm
from hl_quant import hl_listing_short_paper as lsp
from hl_quant import scheduler as sched

ROOT = Path(__file__).resolve().parents[1]
DAY = lsp.DAY_MS
HOUR = lsp.HOUR_MS
T0 = 1_780_000_000_000 - (1_780_000_000_000 % DAY)  # a UTC midnight


def _candle(t: int, close: float, base_vol: float) -> dict:
    return {"t": t, "T": t + DAY - 1, "o": str(close), "h": str(close), "l": str(close), "c": str(close), "v": str(base_vol)}


# --------------------------------------------------------------------------------------------
# 1. Pure listing-short helpers
# --------------------------------------------------------------------------------------------


def test_entry_gate_waits_until_close_of_day1_then_checks_volume() -> None:
    cfg = lsp.ListingShortConfig()
    bars = [_candle(T0, 1.0, 15_000_000), _candle(T0 + DAY, 1.0, 10_000_000)]  # $25M over day 0..1
    assert lsp.evaluate_listing_entry(bars, now_ms=T0 + DAY + HOUR, cfg=cfg)["action"] == "wait"
    ok = lsp.evaluate_listing_entry(bars, now_ms=T0 + 2 * DAY + HOUR, cfg=cfg)
    assert ok["action"] == "enter" and ok["first_days_volume_usd"] == pytest.approx(25_000_000)
    stale = lsp.evaluate_listing_entry(bars, now_ms=T0 + 2 * DAY + 25 * HOUR, cfg=cfg)
    assert stale == {"action": "skip", "reason": "stale_listing", "day0_ms": T0}


def test_entry_gate_skips_thin_listings() -> None:
    cfg = lsp.ListingShortConfig()
    bars = [_candle(T0, 2.0, 1_000_000), _candle(T0 + DAY, 2.0, 1_000_000)]  # $4M
    res = lsp.evaluate_listing_entry(bars, now_ms=T0 + 2 * DAY + HOUR, cfg=cfg)
    assert res["action"] == "skip" and res["reason"] == "thin_listing"


def test_entry_gate_rejects_coins_older_than_the_lookback_window() -> None:
    cfg = lsp.ListingShortConfig()
    window_start = T0 - 60 * DAY
    old = [_candle(window_start + i * DAY, 1.0, 50_000_000) for i in range(62)]
    res = lsp.evaluate_listing_entry(old, now_ms=T0 + 2 * DAY + HOUR, cfg=cfg, window_start_ms=window_start)
    assert res["action"] == "skip" and res["reason"] == "not_fresh_listing"


def test_detect_new_listings_ignores_known_and_delisted() -> None:
    universe = [{"name": "BTC"}, {"name": "NEW"}, {"name": "DEAD", "isDelisted": True}]
    assert lsp.detect_new_listings(universe, {"BTC": 1}, now_ms=2) == ["NEW"]


def test_mtm_and_exit_rules() -> None:
    cfg = lsp.ListingShortConfig()
    pos = lsp.ListingPosition(
        coin="NEW", entry_ms=0, entry_px=1.0, size=1000.0, notional_usd=1000.0,
        btc_entry_px=50_000.0, btc_size=0.03, day0_ms=0, first_days_volume_usd=3e7,
    )
    # short gains 300, BTC hedge (1500 notional) loses 10% -> -150
    assert lsp.position_mtm(pos, 0.7, 45_000.0) == pytest.approx(300.0 - 150.0)
    assert lsp.exit_reason(pos, mark_px=2.0, now_ms=1, delisted=False, cfg=cfg) == "catastrophe_stop"
    assert lsp.exit_reason(pos, mark_px=1.1, now_ms=30 * DAY, delisted=False, cfg=cfg) == "hold_expiry"
    assert lsp.exit_reason(pos, mark_px=1.1, now_ms=1, delisted=True, cfg=cfg) == "delisted"
    assert lsp.exit_reason(pos, mark_px=1.1, now_ms=1, delisted=False, cfg=cfg) is None


# --------------------------------------------------------------------------------------------
# 2. End-to-end paper tick over a mocked HL info API
# --------------------------------------------------------------------------------------------


class _FakeHL:
    def __init__(self) -> None:
        self.universe = [{"name": "BTC"}, {"name": "ETH"}]
        self.marks = {"BTC": 50_000.0, "ETH": 2_000.0}
        self.candles: dict[str, list[dict]] = {}
        self.hourly: dict[str, list[dict]] = {}
        self.funding: dict[str, list[dict]] = {}

    def handler(self, req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        t = body["type"]
        if t == "metaAndAssetCtxs":
            ctxs = [{"markPx": str(self.marks.get(a["name"], 0.0)), "funding": "0.0000125"} for a in self.universe]
            return httpx.Response(200, json=[{"universe": self.universe}, ctxs])
        if t == "candleSnapshot":
            src = self.hourly if body["req"]["interval"] == "1h" else self.candles
            return httpx.Response(200, json=src.get(body["req"]["coin"], []))
        if t == "fundingHistory":
            rows = [r for r in self.funding.get(body["coin"], []) if body["startTime"] <= r["time"] <= body["endTime"]]
            return httpx.Response(200, json=rows)
        return httpx.Response(400)


def test_listing_short_tick_lifecycle(tmp_path: Path) -> None:
    hl = _FakeHL()
    cfg = lsp.ListingShortConfig(starting_capital_usd=100_000.0)
    with httpx.Client(transport=httpx.MockTransport(hl.handler)) as client:
        # Bootstrap: existing universe is only recorded, nothing traded.
        r0 = lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=T0 - DAY)
        assert r0["summary"]["open_positions"] == 0 and r0["summary"]["pending_listings"] == 0

        # A new perp appears on day 0 -> pending, waits for the close of day 1.
        hl.universe.append({"name": "NEW"})
        hl.marks["NEW"] = 1.0
        hl.candles["NEW"] = [_candle(T0, 1.0, 12_000_000)]
        r1 = lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=T0 + HOUR)
        assert r1["summary"]["pending_listings"] == 1 and r1["summary"]["open_positions"] == 0

        # Idempotent clock: a duplicate invocation 2 minutes later is skipped.
        dup = lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=T0 + HOUR + 120_000)
        assert dup["skipped"] is True

        # Close of day 1 with $24M day-0..1 volume -> enter short + 1.5x BTC hedge.
        hl.candles["NEW"].append(_candle(T0 + DAY, 1.0, 12_000_000))
        entry_ms = T0 + 2 * DAY + HOUR
        r2 = lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=entry_ms)
        assert r2["summary"]["open_positions"] == 1
        st = json.loads((tmp_path / "state.json").read_text())
        pos = st["positions"]["NEW"]
        assert pos["notional_usd"] == pytest.approx(10_000.0, rel=1e-3)
        assert pos["btc_size"] * 50_000.0 == pytest.approx(1.5 * pos["notional_usd"], rel=1e-6)

        # Funding: NEW +0.01% (short receives), BTC +0.00125% (hedge pays) over one hour.
        hl.funding["NEW"] = [{"time": entry_ms + HOUR, "fundingRate": "0.0001"}]
        hl.funding["BTC"] = [{"time": entry_ms + HOUR, "fundingRate": "0.0000125"}]
        r3 = lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=entry_ms + 2 * HOUR)
        expected_funding = 0.0001 * 10_000.0 - 0.0000125 * 15_000.0
        assert r3["summary"]["funding_pnl_usd"] == pytest.approx(expected_funding, abs=0.05)

        # Squeeze to 2x entry -> catastrophe stop, trade persisted.
        hl.marks["NEW"] = 2.05
        r4 = lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=entry_ms + 5 * HOUR)
    assert r4["summary"]["open_positions"] == 0
    assert r4["closed_trades"][0]["exit_reason"] == "catastrophe_stop"
    trades = pd.read_parquet(tmp_path / "trades.parquet")
    assert len(trades) == 1 and trades["net_pnl_usd"].iloc[0] < -9_000.0
    ticks = pd.read_parquet(tmp_path / "ticks.parquet")
    assert len(ticks) == 5  # duplicate invocation did not append a tick
    # Equity identity: start + realized + funding - costs (flat book).
    s = r4["summary"]
    assert s["equity_usd"] == pytest.approx(100_000.0 + s["realized_pnl_usd"] + s["funding_pnl_usd"] - s["costs_usd"], abs=0.05)


def test_listing_short_skips_thin_listing_and_logs_reason(tmp_path: Path) -> None:
    hl = _FakeHL()
    with httpx.Client(transport=httpx.MockTransport(hl.handler)) as client:
        lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, now_ms=T0 - DAY)
        hl.universe.append({"name": "THIN"})
        hl.marks["THIN"] = 0.5
        hl.candles["THIN"] = [_candle(T0, 0.5, 1_000_000), _candle(T0 + DAY, 0.5, 1_000_000)]
        lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, now_ms=T0 + HOUR)
        res = lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, now_ms=T0 + 2 * DAY + HOUR)
    st = json.loads((tmp_path / "state.json").read_text())
    assert res["summary"]["open_positions"] == 0 and st["pending"] == {}
    assert st["skipped"][-1]["coin"] == "THIN" and st["skipped"][-1]["reason"] == "thin_listing"


def test_listing_short_registered_in_scheduler_api_and_metrics() -> None:
    jobs = {j.name: j for j in sched.build_job_specs()}
    job = jobs["listing_short_paper"]
    assert job.readonly and job.minutes == (38,) and job.ledger_lock_name == "listing_short_paper"
    cmd = job.build_command(ROOT, Path("/tmp/hl-data"), False)
    assert cmd[1].endswith("scripts/analytics/run_hl_listing_short_paper_tick.py")
    assert "/tmp/hl-data/paper/hl_listing_short_paper" in cmd
    from hl_quant.api import app as api_app

    assert api_app.ARTIFACT_SLA_MINUTES["listing_short_paper"] == 180
    assert "listing_short_paper" in Path(ROOT / "src/hl_quant/metrics.py").read_text()


def test_funding_is_valued_at_settlement_price_not_tick_mark(tmp_path: Path) -> None:
    """Codex P2: a 1% settlement at $1 must book $1/unit even if the mark is $2.10 at the next tick."""
    assert lsp.funding_usd_per_unit([(T0 + 5 * HOUR, 0.01)], {T0 + 5 * HOUR: 1.0}, fallback_px=2.1) == pytest.approx(0.01)
    assert lsp.funding_usd_per_unit([(T0 + 5 * HOUR, 0.01)], {}, fallback_px=2.0) == pytest.approx(0.02)

    hl = _FakeHL()
    cfg = lsp.ListingShortConfig(starting_capital_usd=100_000.0)
    with httpx.Client(transport=httpx.MockTransport(hl.handler)) as client:
        lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=T0 - DAY)
        hl.universe.append({"name": "NEW"})
        hl.marks["NEW"] = 1.0
        hl.candles["NEW"] = [_candle(T0, 1.0, 12_000_000), _candle(T0 + DAY, 1.0, 12_000_000)]
        lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=T0 + HOUR)
        entry_ms = T0 + 2 * DAY + HOUR
        lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=entry_ms)
        settle = entry_ms - (entry_ms % HOUR) + HOUR
        hl.funding["NEW"] = [{"time": settle, "fundingRate": "0.01"}]
        hl.hourly["NEW"] = [{"t": settle, "o": "1.0", "c": "1.0"}]
        hl.hourly["BTC"] = [{"t": settle, "o": "50000", "c": "50000"}]
        hl.marks["NEW"] = 1.5  # moved after settlement, below the catastrophe stop
        res = lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=settle + 3 * HOUR)
    size = json.loads((tmp_path / "state.json").read_text())["positions"]["NEW"]["size"]
    assert res["summary"]["funding_pnl_usd"] == pytest.approx(0.01 * size * 1.0, rel=1e-6)


def test_resume_keeps_ledger_starting_capital(tmp_path: Path) -> None:
    """Codex P2: resuming a $100k ledger with the $50k default must not fabricate a 50% drawdown."""
    hl = _FakeHL()
    with httpx.Client(transport=httpx.MockTransport(hl.handler)) as client:
        lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=lsp.ListingShortConfig(starting_capital_usd=100_000.0), now_ms=T0)
        res = lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=lsp.ListingShortConfig(), now_ms=T0 + HOUR)
    s = res["summary"]
    assert s["equity_usd"] == pytest.approx(100_000.0)
    assert s["starting_capital_usd"] == pytest.approx(100_000.0)
    assert s["current_dd_pct"] == pytest.approx(0.0) and s["entries_halted"] is False


# --------------------------------------------------------------------------------------------
# 3. HLP hedge funding drag is side-aware
# --------------------------------------------------------------------------------------------


def _hlp_state(signed_ntl: float) -> dict:
    return {
        "marginSummary": {"accountValue": "1000000"},
        "assetPositions": [
            {"position": {"coin": "BTC", "szi": "1" if signed_ntl > 0 else "-1", "positionValue": str(abs(signed_ntl)), "entryPx": "1"}}
        ],
    }


def test_hlp_short_hedge_earns_positive_funding() -> None:
    # HLP is net long BTC -> recommended hedge is a SHORT, which receives +10.95% APR funding.
    rep = hdh.analyze_hlp_vault_delta(_hlp_state(500_000.0), autopilot_hlp_alloc_usd=100_000.0, funding_rates_hourly={"BTC": 0.0000125})
    assert rep["recommended_hedges"][0]["hedge_side"] == "SHORT"
    assert rep["est_hedge_funding_drag_source"] == "live_funding"
    # hedge 50k short * 10.95% = -5,475 USD/yr -> -5.475% of the 100k allocation (income, not cost)
    assert rep["est_hedge_funding_drag_apr_pct"] == pytest.approx(-5.475, abs=0.01)


def test_hlp_long_hedge_pays_and_missing_rates_keep_conservative_fallback() -> None:
    rep_long = hdh.analyze_hlp_vault_delta(_hlp_state(-500_000.0), autopilot_hlp_alloc_usd=100_000.0, funding_rates_hourly={"BTC": 0.0000125})
    assert rep_long["est_hedge_funding_drag_apr_pct"] == pytest.approx(5.475, abs=0.01)
    rep_none = hdh.analyze_hlp_vault_delta(_hlp_state(500_000.0), autopilot_hlp_alloc_usd=100_000.0)
    assert rep_none["est_hedge_funding_drag_source"] == "conservative_10pct"
    assert rep_none["est_hedge_funding_drag_apr_pct"] == pytest.approx(5.0, abs=0.01)  # 10% of 50k hedge / 100k


# --------------------------------------------------------------------------------------------
# 4. USDT0 equilibrium from the live USDC/USDT rate
# --------------------------------------------------------------------------------------------


def _cex_client(binance: httpx.Response | None, bybit: httpx.Response | None) -> httpx.Client:
    def handler(req: httpx.Request) -> httpx.Response:
        if str(req.url) == evm.BINANCE_USDCUSDT_BOOK_URL and binance is not None:
            return binance
        if str(req.url) == evm.BYBIT_USDCUSDT_TICKER_URL and bybit is not None:
            return bybit
        return httpx.Response(503)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_usdt0_equilibrium_prefers_binance_then_bybit_then_constant() -> None:
    with _cex_client(httpx.Response(200, json={"bidPrice": "1.0008", "askPrice": "1.0010"}), None) as c:
        assert evm.fetch_cex_usdc_usdt_equilibrium_bps(c) == (pytest.approx(9.0), "binance_usdcusdt")
    bybit = httpx.Response(200, json={"result": {"list": [{"bid1Price": "0.9997", "ask1Price": "0.9999"}]}})
    with _cex_client(httpx.Response(500), bybit) as c:
        assert evm.fetch_cex_usdc_usdt_equilibrium_bps(c) == (pytest.approx(-2.0), "bybit_usdcusdt")
    implausible = httpx.Response(200, json={"bidPrice": "1.05", "askPrice": "1.06"})
    with _cex_client(implausible, None) as c:
        assert evm.fetch_cex_usdc_usdt_equilibrium_bps(c) == (evm.DEFAULT_USDT0_EQUILIBRIUM_DISCOUNT_BPS, "fallback_constant")


def test_apply_usdt0_equilibrium_removes_false_dislocation() -> None:
    chain = evm.HyperEVMChainHealth(
        chain_id=999, block_number=1, gas_price_gwei=0.1, rpc_latency_ms=10.0,
        usdt0_per_usdc=0.9988, usdt0_peg_discount_bps=-12.0,
        usdt0_dislocation_bps=-22.0, usdt0_dislocation_actionable=True,
    )
    # Global USDC/USDT is itself at -9 bps -> HyperEVM USDT0 is only 3 bps off: not actionable.
    out = evm.apply_usdt0_equilibrium(chain, -9.0, "binance_usdcusdt")
    assert out.usdt0_dislocation_bps == pytest.approx(-3.0)
    assert out.usdt0_dislocation_actionable is False
    assert out.usdt0_equilibrium_source == "binance_usdcusdt"

    # Codex P2: fallback_1.0 on-chain peg placeholder must never trigger actionable dislocation.
    fallback_chain = evm.HyperEVMChainHealth(
        chain_id=999, block_number=1, gas_price_gwei=0.1, rpc_latency_ms=10.0,
        usdt0_per_usdc=1.0, usdt0_peg_discount_bps=0.0, stable_peg_source="fallback_1.0",
    )
    out_fb = evm.apply_usdt0_equilibrium(fallback_chain, -25.0, "binance_usdcusdt")
    assert out_fb.usdt0_dislocation_bps == pytest.approx(0.0)
    assert out_fb.usdt0_dislocation_actionable is False
    assert out_fb.usdt0_equilibrium_source == "binance_usdcusdt"


def test_stable_peg_equilibrium_direction_follows_live_dislocation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Codex P2: pool at -5 bps vs CEX equilibrium -25 bps is a +20 bps dislocation -> buy USDT0 with USDC."""
    import math

    usdc_addr = evm.HYPEREVM_TOKENS["USDC"][0].lower()
    usdt0_addr = evm.HYPEREVM_TOKENS["USDT0"][0].lower()
    sq = "0x" + hex(int(math.sqrt(0.9995) * (2**96)))[2:].rjust(64, "0")
    liq = "0x" + hex(int(1e16))[2:].rjust(64, "0")
    big_bal = "0x" + hex(int(5e5 * 1e6))[2:].rjust(64, "0")

    def fake_eth_call(_client: httpx.Client, to: str, data: str, rpc_url: str = "") -> str:
        if data == evm.SEL_TOKEN0:
            return "0x" + usdc_addr.replace("0x", "").rjust(64, "0")
        if data == evm.SEL_TOKEN1:
            return "0x" + usdt0_addr.replace("0x", "").rjust(64, "0")
        if data == evm.SEL_SLOT0:
            return sq
        if data == evm.SEL_LIQUIDITY:
            return liq
        if data.startswith(evm.SEL_BALANCE_OF):
            return big_bal
        return "0x0"

    monkeypatch.setattr(evm, "eth_call", fake_eth_call)
    with httpx.Client() as client:
        opps = evm.scan_stable_peg_sweep_opportunities(client, equilibrium_offset_bps=-25.0)
    o = opps[0]
    assert o.peg_discount_bps == pytest.approx(-5.0, abs=0.1)
    assert o.direction == "USDT0 -> USDC"  # absolute-peg field unchanged
    assert o.equilibrium_dislocation_bps == pytest.approx(20.0, abs=0.1)
    assert o.equilibrium_direction == "USDC -> USDT0"
    assert o.equilibrium_slippage_25k_bps >= 0.0


# --------------------------------------------------------------------------------------------
# 5. Reverse carry is opt-in in the Spot+Perp paper CLI
# --------------------------------------------------------------------------------------------


def test_spot_perp_cli_reverse_carry_default_off() -> None:
    path = ROOT / "scripts/analytics/run_hl_spot_perp_paper_tick.py"
    spec = importlib.util.spec_from_file_location("spot_perp_cli_wave5", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    import inspect

    param = inspect.signature(mod.main).parameters["enable_reverse_carry"]
    assert param.default.default is False


# --------------------------------------------------------------------------------------------
# 6. Audit hardening regressions (causal window, zero-equity guard, funding pagination/watermark,
#    Live Desk / Doctor / Activity Log / Analytics registration)
# --------------------------------------------------------------------------------------------


def test_entry_gate_never_leaks_day2_volume_when_day1_candle_missing() -> None:
    """Missing day-1 bar must stay in wait instead of slicing day-2 volume into the causal filter."""
    cfg = lsp.ListingShortConfig()
    # Day 0 ($10M) + Day 2 ($50M), Day 1 missing: bars[:2] would wrongly sum $60M and enter.
    bars = [_candle(T0, 1.0, 10_000_000), _candle(T0 + 2 * DAY, 1.0, 50_000_000)]
    res = lsp.evaluate_listing_entry(bars, now_ms=T0 + 2 * DAY + HOUR, cfg=cfg)
    assert res["action"] == "wait" and res["reason"] == "incomplete_first_days"


def test_zero_or_negative_equity_never_opens_ghost_position(tmp_path: Path) -> None:
    hl = _FakeHL()
    cfg = lsp.ListingShortConfig(starting_capital_usd=10_000.0, max_dd_halt_pct=200.0)
    # Seed a ledger whose realized losses pushed equity to <= 0 while DD halt is disabled.
    (tmp_path / "state.json").write_text(
        json.dumps(
            {
                "strategy_id": lsp.STRATEGY_ID,
                "starting_capital_usd": 10_000.0,
                "realized_pnl_usd": -12_000.0,
                "funding_pnl_usd": 0.0,
                "costs_usd": 0.0,
                "hwm_equity_usd": 10_000.0,
                "max_dd_pct": 100.0,
                "last_tick_ms": T0,
                "last_funding_ms": T0,
                "bootstrapped": True,
                "known_coins": {"BTC": T0, "ETH": T0, "NEW": T0},
                "pending": {"NEW": {"first_seen_ms": T0, "status": "pending"}},
                "positions": {},
                "skipped": [],
                "closed_trades_count": 0,
                "winning_trades_count": 0,
            }
        ),
        encoding="utf-8",
    )
    hl.universe.append({"name": "NEW"})
    hl.marks["NEW"] = 1.0
    hl.candles["NEW"] = [_candle(T0, 1.0, 15_000_000), _candle(T0 + DAY, 1.0, 15_000_000)]
    with httpx.Client(transport=httpx.MockTransport(hl.handler)) as client:
        res = lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=T0 + 2 * DAY + HOUR)
    st = json.loads((tmp_path / "state.json").read_text())
    assert res["summary"]["open_positions"] == 0 and st["positions"] == {}
    assert st["skipped"][-1]["reason"] == "non_positive_equity"


def test_funding_watermark_does_not_drop_delayed_settlement_or_truncate_over_500_rows(tmp_path: Path) -> None:
    """An empty response right after :00 must not skip that hour, and >500 rows must paginate."""
    hl = _FakeHL()
    cfg = lsp.ListingShortConfig(starting_capital_usd=100_000.0)
    with httpx.Client(transport=httpx.MockTransport(hl.handler)) as client:
        lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=T0 - DAY)
        hl.universe.append({"name": "NEW"})
        hl.marks["NEW"] = 1.0
        hl.candles["NEW"] = [_candle(T0, 1.0, 15_000_000), _candle(T0 + DAY, 1.0, 15_000_000)]
        lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=T0 + HOUR)
        entry_ms = T0 + 2 * DAY + HOUR
        lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=entry_ms)

        # Tick at entry_ms + HOUR + 2s BEFORE the settlement at entry_ms + HOUR is published -> []
        settle = entry_ms + HOUR
        r_early = lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=settle + 2_000)
        assert r_early["summary"]["funding_pnl_usd"] == pytest.approx(0.0)

        # Now HL publishes that delayed settlement; next tick must capture it (and not double-count on a third tick).
        hl.funding["NEW"] = [{"time": settle, "fundingRate": "0.001"}]
        r_catch = lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=settle + 30 * 60_000)
        size = json.loads((tmp_path / "state.json").read_text())["positions"]["NEW"]["size"]
        expected = 0.001 * size * 1.0
        assert r_catch["summary"]["funding_pnl_usd"] == pytest.approx(expected, rel=1e-6)
        r_repeat = lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=settle + 50 * 60_000)
        assert r_repeat["summary"]["funding_pnl_usd"] == pytest.approx(expected, rel=1e-6)

    # Pagination test: 520 hourly settlements served in pages of 500 must all be summed.
    all_rows = [{"time": T0 + (i + 1) * HOUR, "fundingRate": "0.0001"} for i in range(520)]

    def paged_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        if body["type"] == "fundingHistory":
            rows = [r for r in all_rows if body["startTime"] <= r["time"] <= body["endTime"]]
            return httpx.Response(200, json=rows[:500])
        if body["type"] == "candleSnapshot":
            return httpx.Response(200, json=[])
        return httpx.Response(400)

    with httpx.Client(transport=httpx.MockTransport(paged_handler)) as client:
        usd_per_unit, max_t = lsp._fetch_funding_usd_per_unit(
            client, "NEW", T0, T0 + 525 * HOUR, fallback_px=2.0, info_url=lsp.HL_INFO_URL
        )
    assert max_t == T0 + 520 * HOUR
    assert usd_per_unit == pytest.approx(520 * 0.0001 * 2.0, rel=1e-6)


def test_listing_short_full_desk_observability_wiring(tmp_path: Path) -> None:
    """Doctor, canonical IDs, Strategy Detail, Analytics P&L bridge, /api/v1/trades, and Activity Log."""
    from hl_quant import hl_activity_log as act
    from hl_quant import hl_analytics_risk as ar
    from hl_quant import hl_diagnostics_doctor as dd
    from hl_quant import hl_strategy_updates as su
    from hl_quant import hl_telemetry_diagnostics as td
    from hl_quant.diagnostics import doctor as diag_doc

    assert diag_doc._JOB_ARTIFACT_KEY["listing_short_paper"] == "listing_short_paper"
    assert dd.canonical_strategy_id("listing_short") == "listing_short_paper"
    assert "listing_short_paper" in su.STRATEGY_MANDATES
    assert ("listing_short_paper", "hl_listing_short_paper/trades.parquet") in act.TRADE_LEDGERS
    assert td._STRATEGY_FOLDERS["listing_short_paper"] == "hl_listing_short_paper"

    # Run a full open+funding+close lifecycle under data_root/hl_listing_short_paper and verify downstream loaders.
    sleeve_dir = tmp_path / "hl_listing_short_paper"
    hl = _FakeHL()
    cfg = lsp.ListingShortConfig(starting_capital_usd=50_000.0)
    with httpx.Client(transport=httpx.MockTransport(hl.handler)) as client:
        # Delisted coin in seed_coins must be ignored cleanly.
        hl.universe.append({"name": "DEAD", "isDelisted": True})
        lsp.run_listing_short_paper_tick(client, state_dir=sleeve_dir, cfg=cfg, now_ms=T0 - DAY, seed_coins=["DEAD"])
        st0 = json.loads((sleeve_dir / "state.json").read_text())
        assert "DEAD" not in st0["pending"]

        hl.universe.append({"name": "NEW"})
        hl.marks["NEW"] = 1.0
        hl.candles["NEW"] = [_candle(T0, 1.0, 15_000_000), _candle(T0 + DAY, 1.0, 15_000_000)]
        lsp.run_listing_short_paper_tick(client, state_dir=sleeve_dir, cfg=cfg, now_ms=T0 + HOUR)
        entry_ms = T0 + 2 * DAY + HOUR
        lsp.run_listing_short_paper_tick(client, state_dir=sleeve_dir, cfg=cfg, now_ms=entry_ms)

        # Accrue funding + unrealized price gain while position is open.
        hl.funding["NEW"] = [{"time": entry_ms + HOUR, "fundingRate": "0.002"}]
        hl.marks["NEW"] = 0.85
        r_open = lsp.run_listing_short_paper_tick(client, state_dir=sleeve_dir, cfg=cfg, now_ms=entry_ms + 2 * HOUR)

        # Open position visible in Strategy Detail, Analytics P&L bridge (non-zero waterfall), and /api/v1/trades.
        detail = su.build_strategy_detail_payload(tmp_path, "listing_short_paper")
        assert detail is not None and detail["mandate"] and len(detail["positions"]) == 1
        an_open = ar.build_desk_analytics_payload(tmp_path)
        lb_open = next(r for r in an_open["leaderboard"] if r["id"] == "listing_short_paper")
        assert lb_open["is_experimental"] is True
        bridge_open = lb_open["pnl_bridge"]
        assert bridge_open["gross_funding_usd"] == pytest.approx(r_open["summary"]["funding_pnl_usd"], abs=0.05)
        assert bridge_open["gross_basis_or_pair_mtm_usd"] == pytest.approx(r_open["summary"]["unrealized_pnl_usd"], abs=0.05)
        assert bridge_open["total_execution_costs_usd"] == pytest.approx(-r_open["summary"]["costs_usd"], abs=0.05)
        assert bridge_open["net_total_pnl_usd"] == pytest.approx(r_open["summary"]["net_pnl_usd"], abs=0.05)
        # Codex P2: directional exposure reflects actual $7.5k long BTC - $4.25k short NEW = +$3.25k net exposure.
        audit_open = lb_open["neutrality_audit"]
        assert r_open["summary"]["net_dollar_exposure_usd"] > 2_500.0
        assert audit_open["max_net_directional_usd_24h"] == pytest.approx(
            abs(r_open["summary"]["net_dollar_exposure_usd"]), abs=5.0
        )
        assert audit_open["max_net_directional_pct_nav"] > 4.5

        tr_open = td.build_trades_payload(tmp_path, strategy="listing_short_paper", status="open")
        assert tr_open["count"] == 1
        o_row = tr_open["trades"][0]
        assert o_row["status"] == "open" and o_row["pair"] == "NEW"
        assert o_row["direction"] == "short_listing/long_btc"
        assert o_row["funding_pnl_usd"] == pytest.approx(r_open["summary"]["funding_pnl_usd"], abs=0.05)
        assert o_row["basis_pnl_usd"] == pytest.approx(r_open["summary"]["unrealized_pnl_usd"], abs=0.05)
        assert o_row["net_pnl_usd"] == pytest.approx(r_open["summary"]["net_pnl_usd"], abs=0.05)
        assert o_row["hold_hours"] == pytest.approx(2.0, abs=0.05)

        # Close position -> visible in Activity Log, Analytics P&L bridge, and filtered/unfiltered /api/v1/trades.
        hl.marks["NEW"] = 0.7
        r_close = lsp.run_listing_short_paper_tick(client, state_dir=sleeve_dir, cfg=cfg, now_ms=entry_ms + 31 * DAY)

    an_closed = ar.build_desk_analytics_payload(tmp_path)
    lb_closed = next(r for r in an_closed["leaderboard"] if r["id"] == "listing_short_paper")
    bridge_closed = lb_closed["pnl_bridge"]
    assert bridge_closed["gross_basis_or_pair_mtm_usd"] == pytest.approx(r_close["summary"]["realized_pnl_usd"], abs=0.05)
    assert bridge_closed["total_execution_costs_usd"] == pytest.approx(-r_close["summary"]["costs_usd"], abs=0.05)
    assert bridge_closed["net_total_pnl_usd"] == pytest.approx(r_close["summary"]["net_pnl_usd"], abs=0.05)

    tr_filt = td.build_trades_payload(tmp_path, strategy="listing_short_paper", status="all")
    tr_all = td.build_trades_payload(tmp_path, status="all")
    assert tr_filt["count"] == 1 and tr_all["count"] == 1
    c_row = tr_filt["trades"][0]
    assert c_row["status"] == "closed" and c_row["pair"] == "NEW"
    assert c_row["exit_reason"] == "max_hold" and c_row["exit_reason_raw"] == "hold_expiry"
    assert c_row["basis_pnl_usd"] == pytest.approx(r_close["summary"]["realized_pnl_usd"], abs=0.05)
    assert c_row["funding_pnl_usd"] == pytest.approx(r_close["summary"]["funding_pnl_usd"], abs=0.05)
    assert c_row["round_trip_cost_usd"] == pytest.approx(r_close["summary"]["costs_usd"], abs=0.05)
    assert c_row["net_pnl_usd"] == pytest.approx(r_close["summary"]["net_pnl_usd"], abs=0.05)
    assert c_row["hold_hours"] == pytest.approx(31.0 * 24.0, abs=0.1)

    log_payload = act.build_activity_log_payload(tmp_path, tail_fn=lambda _p, _n: [])
    trade_evts = [e for e in log_payload["events"] if e["strategy_id"] == "listing_short_paper" and e["category"] == "trade"]
    assert len(trade_evts) == 1
    assert trade_evts[0]["context"]["action"] == "CLOSE_SHORT"
    assert trade_evts[0]["context"]["final_net_pnl_usd"] > 0.0


def test_listing_short_persists_net_exposure_for_neutrality_audit(tmp_path: Path) -> None:
    """Codex P2: a $10k listing short with its $15k BTC hedge is +$5k net, not $0 in the risk audit."""
    from hl_quant import hl_analytics_risk as ar

    hl = _FakeHL()
    cfg = lsp.ListingShortConfig(starting_capital_usd=100_000.0)
    with httpx.Client(transport=httpx.MockTransport(hl.handler)) as client:
        lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=T0 - DAY)
        hl.universe.append({"name": "NEW"})
        hl.marks["NEW"] = 1.0
        hl.candles["NEW"] = [_candle(T0, 1.0, 12_000_000), _candle(T0 + DAY, 1.0, 12_000_000)]
        lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=T0 + HOUR)
        res = lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=T0 + 2 * DAY + HOUR)
    s = res["summary"]
    assert s["net_dollar_exposure_usd"] == pytest.approx(0.5 * 10_000.0, rel=1e-3)
    assert s["net_delta_pct"] == pytest.approx(s["net_dollar_exposure_usd"] / s["equity_usd"] * 100.0, abs=1e-3)
    st = json.loads((tmp_path / "state.json").read_text())
    assert st["net_dollar_exposure_usd"] == s["net_dollar_exposure_usd"]
    assert "net_delta_pct" in pd.read_parquet(tmp_path / "ticks.parquet").columns

    data_root = tmp_path.parent / "audit_root"
    (data_root / "hl_listing_short_paper").mkdir(parents=True, exist_ok=True)
    for f in ("state.json", "ticks.parquet"):
        (data_root / "hl_listing_short_paper" / f).write_bytes((tmp_path / f).read_bytes())
    audit = ar._compute_row_neutrality_audit(data_root, "listing_short_paper", {"equity_usd": s["equity_usd"]})
    assert audit["max_net_directional_usd_24h"] == pytest.approx(5_000.0, rel=1e-2)
    assert audit["max_net_directional_pct_nav"] > 0.0


def test_usdt0_dislocation_not_actionable_without_onchain_peg() -> None:
    """Codex P2: the fallback 1.0 placeholder peg vs a -25 bps CEX equilibrium must not be actionable."""
    chain = evm.HyperEVMChainHealth(
        chain_id=999, block_number=1, gas_price_gwei=0.1, rpc_latency_ms=10.0,
        usdt0_per_usdc=1.0, usdt0_peg_discount_bps=0.0, stable_peg_source="fallback_1.0",
    )
    out = evm.apply_usdt0_equilibrium(chain, -25.0, "binance_usdcusdt")
    assert out.usdt0_dislocation_bps == pytest.approx(25.0)
    assert out.usdt0_dislocation_actionable is False
    observed = evm.apply_usdt0_equilibrium(
        evm.HyperEVMChainHealth(
            chain_id=999, block_number=1, gas_price_gwei=0.1, rpc_latency_ms=10.0,
            usdt0_per_usdc=1.0, usdt0_peg_discount_bps=0.0, stable_peg_source="prjx_usdc_usdt0_1bp",
        ),
        -25.0,
        "binance_usdcusdt",
    )
    assert observed.usdt0_dislocation_actionable is True
