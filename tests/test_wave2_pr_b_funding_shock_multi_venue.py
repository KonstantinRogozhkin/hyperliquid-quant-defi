from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from hl_quant import cex_perp_public as cex
from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_autopilot as ap
from hl_quant import hl_capital_efficiency as ce
from hl_quant import hl_cex_dex_paper as cxd
from hl_quant import hl_cross_dex_paper as cdp
from hl_quant import hl_portfolio_netting as net_mod
from hl_quant import hl_strategy_updates as su
from hl_quant import hl_xsec_alpha_paper as xsec
from hl_quant import hl_xs_funding_shock_paper as xsfs
from hl_quant import metrics as m_mod
from hl_quant import scheduler
from hl_quant.api import app as api_app
from scripts.analytics import run_hl_cex_dex_paper_tick as cex_cli
from scripts.analytics import run_hl_cross_dex_paper_tick as cd_cli
from scripts.analytics import run_hl_xs_funding_shock_paper_tick as xsfs_cli


def _make_liq30_inputs(now_ms: int, n_coins: int = 12) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Build deterministic hourly candles + funding histories for BTC + n_coins LIQ30 perps."""
    coins = ["BTC"] + [f"ALT{i}" for i in range(n_coins)]
    end_h = (now_ms // xsec.MS_PER_HOUR) * xsec.MS_PER_HOUR
    n_bars = 180
    live_ctxs: dict[str, dict[str, Any]] = {}
    candles: dict[str, list[dict[str, Any]]] = {}
    funding: dict[str, list[dict[str, Any]]] = {}

    for idx, c in enumerate(coins):
        base_px = 60_000.0 if c == "BTC" else (10.0 + idx * 5.0)
        c_bars: list[dict[str, Any]] = []
        f_rows: list[dict[str, Any]] = []
        px = base_px
        for k in range(n_bars):
            t_open = end_h - (n_bars - k) * xsec.MS_PER_HOUR
            btc_step = 0.004 * math.sin(k / 6.0)
            alt_step = (0.8 + 0.1 * (idx % 4)) * btc_step + 0.002 * math.cos((k + idx) / 4.0)
            px = px * math.exp(btc_step if c == "BTC" else alt_step)
            c_bars.append({"t": t_open, "T": t_open + xsec.MS_PER_HOUR - 1, "c": str(round(px, 6))})
            # Positive shock on even alts (recent 8h >> 168h -> short), negative shock on odd alts (-> long)
            base_f = 0.000012
            if k >= n_bars - 8 and c != "BTC":
                shock = (0.00020 * ((idx % 5) + 1)) if (idx % 2 == 0) else (-0.00020 * ((idx % 5) + 1))
            else:
                shock = 0.0
            f_rows.append({"time": t_open, "fundingRate": str(base_f + shock), "premium": "0.0001"})
        live_ctxs[c] = {
            "mark_px": px,
            "oracle_px": px,
            "oi_usd": 500_000_000.0 if c == "BTC" else 12_000_000.0,
            "day_vol_usd": 1_000_000_000.0 if c == "BTC" else 10_000_000.0,
            "funding_hourly": float(f_rows[-1]["fundingRate"]),
            "funding_apr_pct": float(f_rows[-1]["fundingRate"]) * 8760.0 * 100.0,
            "impact_spread_bps": 4.0,
        }
        candles[c] = c_bars
        funding[c] = f_rows
    return live_ctxs, candles, funding


# ---------------------------------------------------------------------------
# 1. Cross-Sectional Funding-Shock Sleeve (LIQ30, 1h Zero-Phase EMA) + 80/20/0 XSec
# ---------------------------------------------------------------------------


def test_xs_funding_shock_sleeve_signal_neutrality_and_full_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    t0 = 1_797_000_000_000
    live_ctxs, candles, funding = _make_liq30_inputs(t0, n_coins=12)
    cfg = xsfs.default_xs_funding_shock_config()
    assert cfg.strategy_id == "xs_funding_shock_paper"
    assert cfg.rev_weight == 0.0
    assert cfg.funding_shock_weight == 1.0
    assert cfg.premium_disloc_weight == 0.0
    assert cfg.rebalance_interval_hours == 1.0
    assert cfg.weight_ema_alpha == pytest.approx(0.08)

    # Pure funding-shock mode must return insufficient_funding_history (not zeros) when funding history is absent
    empty_w, empty_meta = xsec.compute_xsec_target_weights(
        live_ctxs=live_ctxs,
        candles_by_coin=candles,
        funding_by_coin={},
        now_ms=t0,
        cfg=cfg,
        equity_usd=50_000.0,
    )
    assert empty_w == {}
    assert empty_meta["reason"] == "insufficient_funding_history"

    # Tick 1 opens dollar-neutral & BTC-beta-neutral LIQ30 funding-shock basket
    s_dir = tmp_path / "hl_xs_funding_shock_paper"
    res = xsfs.run_xs_funding_shock_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=t0,
        live_ctxs=live_ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
    )
    assert res["skipped"] is False
    st = res["state"]
    assert st["strategy"] == "xs_funding_shock_paper"
    assert res["summary"]["strategy"] == "xs_funding_shock_paper"
    assert len(st["positions"]) >= 10
    assert abs(st["net_dollar_exposure_usd"]) < 500.0
    assert abs(st["net_btc_beta"]) < 0.05
    # High positive funding shock alt (ALT0 -> idx=1, odd -> actually ALT1 idx=2 is even!) gets shorted; negative shock gets longed
    assert st["positions"]["ALT1"]["side"] == "short"
    assert st["positions"]["ALT0"]["side"] == "long"

    # Full platform integration: Autopilot, Capital Efficiency, Netting, Strategy Detail, Metrics, API, Scheduler
    assert "xs_funding_shock_paper" in ce.HYPERCORE_MARGIN_SLEEVES
    sleeves = ap.collect_desk_sleeve_metrics(tmp_path)
    assert "xs_funding_shock_paper" in sleeves
    assert sleeves["xs_funding_shock_paper"]["active"] is True
    weights_ap = ap.compute_autopilot_target_weights(sleeves, cfg=ap.AutopilotConfig(max_xs_funding_shock_weight=0.25))
    assert 0.0 < weights_ap["xs_funding_shock_paper"] <= 0.25 + 1e-6

    net_per_usd, _ = net_mod.extract_sleeve_exposures_per_usd(tmp_path)
    assert "xs_funding_shock_paper" in net_per_usd

    detail = su.build_strategy_detail_payload(tmp_path, "xs_funding_shock_paper")
    assert detail is not None
    assert detail["mandate"]["max_leverage"].startswith("1.5x")

    prom = m_mod.render_prometheus_metrics({"xs_funding_shock_paper": st}, analytics={})
    assert 'strategy="xs_funding_shock_paper",category="Market Neutral"' in prom

    assert api_app.ARTIFACT_SLA_MINUTES["xs_funding_shock_paper"] == 180
    assert api_app.ARTIFACT_FILES["xs_funding_shock_paper"] == "hl_xs_funding_shock_paper/state.json"

    jobs = {j.name: j for j in scheduler.build_job_specs()}
    assert "xs_funding_shock_paper" in jobs
    # Verify xsec_alpha_paper deduplicates funding-shock (delegated to dedicated xs_funding_shock_paper sleeve)
    xsec_cmd = jobs["xsec_alpha_paper"].build_command(Path("/app"), tmp_path, False)
    assert "--funding-shock-weight" in xsec_cmd
    assert xsec_cmd[xsec_cmd.index("--funding-shock-weight") + 1] == "0.0"
    assert "--premium-disloc-weight" in xsec_cmd
    assert xsec_cmd[xsec_cmd.index("--premium-disloc-weight") + 1] == "0.0"

    # Verify CLI roundtrip for xs_funding_shock_paper
    captured: dict[str, Any] = {}

    def fake_xsfs(_client: Any, *, state_dir: Path, cfg: xsec.XSecAlphaConfig, force_rebalance: bool, exit_only: bool) -> dict[str, Any]:
        captured["cfg"] = cfg
        return {"skipped": False, "summary": res["summary"]}

    monkeypatch.setattr(xsfs, "run_xs_funding_shock_paper_tick", fake_xsfs)
    xsfs_cmd = jobs["xs_funding_shock_paper"].build_command(Path("/app"), tmp_path, False)
    cli_out = CliRunner().invoke(xsfs_cli.app, xsfs_cmd[2:])
    assert cli_out.exit_code == 0, cli_out.output
    assert captured["cfg"].weight_ema_alpha == pytest.approx(0.08)
    assert captured["cfg"].rebalance_interval_hours == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 2. Aster DEX (0.0 bps maker) in Cross-DEX + Discrete Multi-Hour Accrual
# ---------------------------------------------------------------------------


def test_aster_quotes_l2_and_discrete_4h_cross_dex_accrual(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def aster_handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if path.endswith("/fapi/v1/premiumIndex"):
            return httpx.Response(
                200,
                json=[
                    {
                        "symbol": "1000PEPEUSDT",
                        "markPrice": "0.0125",
                        "indexPrice": "0.01249",
                        "lastFundingRate": "-0.0004",
                        "nextFundingTime": 1_797_004_800_000,
                    },
                    {
                        "symbol": "SOLUSDT",
                        "markPrice": "150.0",
                        "indexPrice": "150.0",
                        "lastFundingRate": "-0.0008",
                        "nextFundingTime": 1_797_004_800_000,
                    },
                ],
            )
        if path.endswith("/fapi/v1/fundingInfo"):
            return httpx.Response(
                200,
                json=[
                    {"symbol": "1000PEPEUSDT", "fundingIntervalHours": 4},
                    {"symbol": "SOLUSDT", "fundingIntervalHours": 4},
                ],
            )
        if path.endswith("/fapi/v1/ticker/24hr"):
            return httpx.Response(
                200,
                json=[
                    {"symbol": "1000PEPEUSDT", "quoteVolume": "25000000"},
                    {"symbol": "SOLUSDT", "quoteVolume": "80000000"},
                ],
            )
        if path.endswith("/fapi/v1/ticker/bookTicker"):
            return httpx.Response(
                200,
                json=[
                    {"symbol": "1000PEPEUSDT", "bidPrice": "0.01249", "askPrice": "0.01251"},
                    {"symbol": "SOLUSDT", "bidPrice": "149.98", "askPrice": "150.02"},
                ],
            )
        if path.endswith("/fapi/v1/openInterest"):
            sym = req.url.params.get("symbol", "")
            qty = "2000000000" if sym == "1000PEPEUSDT" else "200000"
            return httpx.Response(200, json={"symbol": sym, "openInterest": qty})
        if path.endswith("/fapi/v1/depth"):
            return httpx.Response(
                200,
                json={
                    "bids": [["149.99", "200"], ["149.95", "500"]],
                    "asks": [["150.01", "200"], ["150.05", "500"]],
                },
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(aster_handler)) as client:
        quotes = cds.fetch_aster_quotes(client)
        assert "kPEPE" in quotes
        assert "SOL" in quotes
        sol_q = quotes["SOL"]
        assert sol_q.dex == "aster"
        assert sol_q.funding_interval_h == pytest.approx(4.0)
        # -0.0008 / 4h = -0.0002 / h
        assert sol_q.funding_rate_h == pytest.approx(-0.0002)
        assert sol_q.oi_usd == pytest.approx(30_000_000.0)
        bids, asks = cds.fetch_dex_l2_book(client, "aster", "SOLUSDT")
        assert bids[0][0] == pytest.approx(149.99)
        assert asks[0][0] == pytest.approx(150.01)

    # Verify Cross-DEX opens on Aster (0 bps maker!) and accrues Aster funding ONLY on discrete 4h settlement boundaries!
    # 01:00 UTC -> 02:00 UTC (no 4h crossing) -> 04:00 UTC (exact 4h crossing!)
    t_01 = 1_797_037_200_000  # 2026-12-12 01:00:00 UTC (exact multiple of 3600s; 01 % 4 == 1)
    assert (t_01 // 3_600_000) % 4 == 1
    next_4h = t_01 + 3 * 3_600_000  # 04:00:00 UTC

    hl_q = {
        "SOL": cds.DexMarketQuote("hyperliquid", "SOL", "SOL", 150.0, 0.0001, 87.6, 5e8, 2e8, 0.5, oracle_px=150.0, funding_interval_h=1.0),
    }
    aster_q = {
        "SOL": cds.DexMarketQuote("aster", "SOL", "SOLUSDT", 150.0, -0.0002, -175.2, 8e7, 3e7, 1.0, funding_interval_h=4.0, next_funding_ms=next_4h),
    }
    cfg = cdp.CrossDexPaperConfig(
        enable_aster=True,
        enable_extended=False,
        aster_maker_fee_bps=0.0,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        min_half_life_to_breakeven_ratio=0.0,
        min_streak_spacing_hours=0.0,
        min_tick_interval_ms=0,
    )
    deep_book = ([(149.99, 1000.0)], [(150.01, 1000.0)])
    s_dir = tmp_path / "cross_dex_aster"

    r1 = cdp.run_cross_dex_paper_tick(
        httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(404))),
        state_dir=s_dir,
        cfg=cfg,
        now_ms=t_01,
        hl_quotes=hl_q,
        lighter_quotes={},
        aster_quotes=aster_q,
        book_fetcher=lambda _d, _s: deep_book,
    )
    assert "SOL" in r1["state"]["positions"]
    pos1 = r1["state"]["positions"]["SOL"]
    assert pos1["other_dex"] == "aster"
    assert pos1["discrete_other_settlement"] is True
    assert r1["markets_scanned"]["aster"] == 1

    # Tick at 02:00 UTC (crossed 1h HL settlement, ZERO 4h Aster settlement!)
    r2 = cdp.run_cross_dex_paper_tick(
        httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(404))),
        state_dir=s_dir,
        cfg=cfg,
        now_ms=t_01 + 3_600_000,
        hl_quotes=hl_q,
        lighter_quotes={},
        aster_quotes=aster_q,
        book_fetcher=lambda _d, _s: deep_book,
    )
    pos2 = r2["state"]["positions"]["SOL"]
    assert pos2["cum_hl_funding_usd"] > 0.0
    assert pos2["cum_other_funding_usd"] == pytest.approx(0.0)

    # Tick at 04:00 UTC (crossed 04:00 UTC 4h Aster settlement -> full 4h coupon accrued!)
    r3 = cdp.run_cross_dex_paper_tick(
        httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(404))),
        state_dir=s_dir,
        cfg=cfg,
        now_ms=next_4h,
        hl_quotes=hl_q,
        lighter_quotes={},
        aster_quotes=aster_q,
        book_fetcher=lambda _d, _s: deep_book,
    )
    pos3 = r3["state"]["positions"]["SOL"]
    # Long Aster leg receives -(-0.0002 * 4) * $5,000 = +$4.00 on the 04:00 UTC crossing!
    assert pos3["cum_other_funding_usd"] == pytest.approx(4.0, abs=0.05)

    # Scheduler + CLI roundtrip for --enable-aster
    jobs = {j.name: j for j in scheduler.build_job_specs()}
    cd_cmd = jobs["cross_dex_paper"].build_command(Path("/app"), tmp_path, False)
    assert "--enable-aster" in cd_cmd
    cap_cd: dict[str, Any] = {}

    def fake_cd(_client: Any, *, state_dir: Path, cfg: cdp.CrossDexPaperConfig, exit_only: bool) -> dict[str, Any]:
        cap_cd["cfg"] = cfg
        return {"status": "duplicate_hour_skipped", "tick": {"ts_ms": t_01}}

    monkeypatch.setattr(cdp, "run_cross_dex_paper_tick", fake_cd)
    res_cd_cli = CliRunner().invoke(cd_cli.app, cd_cmd[2:])
    assert res_cd_cli.exit_code == 0, res_cd_cli.output
    assert cap_cd["cfg"].enable_aster is True
    assert cap_cd["cfg"].aster_maker_fee_bps == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 3. Gate.io & Bitget Connectors + Settlement-Clock Blackout Guards (CEXxDEX)
# ---------------------------------------------------------------------------


def test_gate_and_bitget_quotes_and_l2_quanto_conversion() -> None:
    def multi_handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "gateio.ws" in url and url.endswith("/contracts"):
            return httpx.Response(
                200,
                json=[
                    {
                        "name": "ETH_USDT",
                        "status": "trading",
                        "in_delisting": False,
                        "mark_price": "3000.0",
                        "funding_rate": "-0.0004",
                        "funding_interval": 28800,
                        "funding_next_apply": 1_797_033_600,
                        "quanto_multiplier": "0.01",
                        "position_size": 500_000,
                    },
                    {
                        "name": "PEPE_USDT",
                        "status": "trading",
                        "in_delisting": False,
                        "mark_price": "0.000012",
                        "funding_rate": "0.0002",
                        "funding_interval": 14400,
                        "funding_next_apply": 1_797_033_600,
                        "quanto_multiplier": "1000000",
                        "position_size": 1000,
                    },
                ],
            )
        if "gateio.ws" in url and url.endswith("/tickers"):
            return httpx.Response(
                200,
                json=[
                    {"contract": "ETH_USDT", "volume_24h_settle": "120000000", "highest_bid": "2999.5", "lowest_ask": "3000.5"},
                    {"contract": "PEPE_USDT", "volume_24h_settle": "50000000", "highest_bid": "0.0000119", "lowest_ask": "0.0000121"},
                ],
            )
        if "gateio.ws" in url and "/order_book" in url:
            if req.url.params.get("contract") == "ETH_USDT":
                return httpx.Response(
                    200,
                    json={
                        "bids": [{"p": "2999.5", "s": 1000}],  # 1000 * 0.01 = 10 ETH ($30k)
                        "asks": [{"p": "3000.5", "s": 1000}],
                    },
                )
            return httpx.Response(
                200,
                json={
                    "bids": [{"p": "0.000012", "s": 10}],  # 10 * 1e6 tokens = 10k kPEPE units @ $0.012 = $120
                    "asks": [{"p": "0.0000121", "s": 10}],
                },
            )
        if "bitget.com" in url and "/tickers" in url:
            return httpx.Response(
                200,
                json={
                    "code": "00000",
                    "data": [
                        {
                            "symbol": "SOLUSDT",
                            "markPrice": "150.0",
                            "bidPr": "149.95",
                            "askPr": "150.05",
                            "usdtVolume": "95000000",
                            "holdingAmount": "200000",
                        }
                    ],
                },
            )
        if "bitget.com" in url and "/current-fund-rate" in url:
            return httpx.Response(
                200,
                json={
                    "code": "00000",
                    "data": [
                        {
                            "symbol": "SOLUSDT",
                            "fundingRate": "-0.0006",
                            "fundingRateInterval": "8",
                            "nextUpdate": "1797033600000",
                        }
                    ],
                },
            )
        if "bitget.com" in url and "/merge-depth" in url:
            return httpx.Response(
                200,
                json={
                    "code": "00000",
                    "data": {
                        "bids": [["149.95", "100"], ["149.90", "200"]],
                        "asks": [["150.05", "100"], ["150.10", "200"]],
                    },
                },
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(multi_handler)) as client:
        gate_q = cex.fetch_gate_live_quotes(client, coins={"ETH", "kPEPE"})
        assert "ETH" in gate_q and "kPEPE" in gate_q
        assert gate_q["ETH"].oi_usd == pytest.approx(500_000 * 0.01 * 3000.0)
        assert gate_q["ETH"].funding_interval_h == pytest.approx(8.0)
        assert gate_q["kPEPE"].mark_px == pytest.approx(0.012)

        # Verify Gate L2 quanto_multiplier conversion & kPEPE USD notional invariance!
        gb, ga = cex.fetch_cex_l2_book(client, "gate", "ETH_USDT", hl_coin="ETH")
        assert gb[0] == pytest.approx((2999.5, 10.0))
        assert ga[0] == pytest.approx((3000.5, 10.0))
        pb, _ = cex.fetch_cex_l2_book(client, "gate", "PEPE_USDT", hl_coin="kPEPE")
        assert pb[0][0] == pytest.approx(0.012)
        assert pb[0][0] * pb[0][1] == pytest.approx(10 * 1_000_000 * 0.000012)

        bg_q = cex.fetch_bitget_live_quotes(client, coins={"SOL"})
        assert "SOL" in bg_q
        assert bg_q["SOL"].oi_usd == pytest.approx(30_000_000.0)
        assert bg_q["SOL"].funding_rate_h == pytest.approx(-0.0006 / 8.0)
        bb, ba = cex.fetch_cex_l2_book(client, "bitget", "SOLUSDT", hl_coin="SOL")
        assert bb[0] == pytest.approx((149.95, 100.0))
        assert ba[0] == pytest.approx((150.05, 100.0))


def test_cex_dex_5venue_gate_bitget_and_settlement_blackout_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Exact 08:00:00 UTC anchor
    t_0800 = 1_797_062_400_000  # 2026-12-12 08:00:00 UTC
    assert (t_0800 // 3_600_000) % 8 == 0
    t_0750 = t_0800 - 10 * 60_000  # 10m BEFORE 08:00 settlement -> inside 15m entry blackout!
    t_0730 = t_0800 - 30 * 60_000  # 30m BEFORE 08:00 settlement -> outside 15m entry blackout!
    t_0810 = t_0800 + 10 * 60_000  # 10m AFTER 08:00 settlement -> inside 25m soft-exit blackout!
    t_0830 = t_0800 + 30 * 60_000  # 30m AFTER 08:00 settlement -> outside 25m soft-exit blackout!

    hl_q = {
        "ETH": cds.DexMarketQuote("hyperliquid", "ETH", "ETH", 3000.0, 0.00010, 87.6, 5e8, 2e8, 0.5, oracle_px=3000.0, funding_interval_h=1.0),
        "SOL": cds.DexMarketQuote("hyperliquid", "SOL", "SOL", 150.0, 0.00012, 105.1, 4e8, 1.5e8, 0.5, oracle_px=150.0, funding_interval_h=1.0),
    }
    cex_maps = {
        "gate": {
            "ETH": cds.DexMarketQuote("gate", "ETH", "ETH_USDT", 3000.0, -0.00005, -43.8, 9e7, 4e7, 1.0, funding_interval_h=8.0, next_funding_ms=t_0800),
        },
        "bitget": {
            "SOL": cds.DexMarketQuote("bitget", "SOL", "SOLUSDT", 150.0, -0.00005, -43.8, 8e7, 3e7, 1.0, funding_interval_h=8.0, next_funding_ms=t_0800),
        },
    }
    deep_book = ([(2999.9, 100.0)], [(3000.1, 100.0)])
    sol_book = ([(149.99, 2000.0)], [(150.01, 2000.0)])

    def fake_book(venue: str, sym: str, coin: str = "") -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        c = coin or sym
        return sol_book if "SOL" in c else deep_book

    cfg = cxd.CexDexPaperConfig(
        enabled_cex_venues=("okx", "bybit", "binance", "gate", "bitget"),
        cex_entry_blackout_min=15.0,
        cex_soft_exit_blackout_min=25.0,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        min_half_life_to_breakeven_ratio=0.0,
        min_hold_hours_before_soft_exit=0.0,
        require_cost_or_ewma_for_soft_exit=False,
        exit_confirm_ticks=1,
        min_negative_exit_ticks=1,
        enforce_cex_settlement_clock=False,
        min_tick_interval_ms=60_000,
    )

    # 1. Pre-settlement entry blackout [T-15m, T-0m]: blocked at 07:50 UTC with timing_gate!
    s_block = tmp_path / "cex_blackout_entry"
    r_blk = cxd.run_cex_dex_paper_tick(
        state_dir=s_block,
        cfg=cfg,
        now_ms=t_0750,
        hl_quotes=hl_q,
        cex_quotes_by_venue=cex_maps,
        book_fetcher=fake_book,
    )
    assert not r_blk["state"]["positions"]
    assert r_blk["state"]["gate_rejections"].get("timing_gate", 0) >= 2

    # 2. Outside entry blackout (07:30 UTC): opens both Gate.io (ETH) and Bitget (SOL)!
    s_open = tmp_path / "cex_5venue_open"
    r_open = cxd.run_cex_dex_paper_tick(
        state_dir=s_open,
        cfg=cfg,
        now_ms=t_0730,
        hl_quotes=hl_q,
        cex_quotes_by_venue=cex_maps,
        book_fetcher=fake_book,
    )
    pos_map = r_open["state"]["positions"]
    assert pos_map["ETH"]["cex_venue"] == "gate"
    assert pos_map["SOL"]["cex_venue"] == "bitget"
    v_brk = r_open["state"]["risk_telemetry"]["venue_breakdown_usd"]
    assert "Gate.io" in v_brk and "Bitget" in v_brk

    # 3. Post-settlement soft-exit blackout [T-0m, T+25m]:
    # At 08:10 UTC: ETH experiences mild negative carry (-8% -> soft exit -> DEFERRED!),
    # while SOL experiences emergency negative flip (-65% -> protective hard_flip -> EXITS IMMEDIATELY!).
    hl_q_decay = {
        "ETH": cds.DexMarketQuote("hyperliquid", "ETH", "ETH", 3000.0, -0.000009, -8.0, 5e8, 2e8, 0.5, oracle_px=3000.0, funding_interval_h=1.0),
        "SOL": cds.DexMarketQuote("hyperliquid", "SOL", "SOL", 150.0, -0.000075, -65.7, 4e8, 1.5e8, 0.5, oracle_px=150.0, funding_interval_h=1.0),
    }
    cex_maps_decay = {
        "gate": {
            "ETH": cds.DexMarketQuote("gate", "ETH", "ETH_USDT", 3000.0, 0.0, 0.0, 9e7, 4e7, 1.0, funding_interval_h=8.0, next_funding_ms=t_0800 + 8 * 3_600_000),
        },
        "bitget": {
            "SOL": cds.DexMarketQuote("bitget", "SOL", "SOLUSDT", 150.0, 0.0, 0.0, 8e7, 3e7, 1.0, funding_interval_h=8.0, next_funding_ms=t_0800 + 8 * 3_600_000),
        },
    }
    r_post10 = cxd.run_cex_dex_paper_tick(
        state_dir=s_open,
        cfg=cfg,
        now_ms=t_0810,
        hl_quotes=hl_q_decay,
        cex_quotes_by_venue=cex_maps_decay,
        book_fetcher=fake_book,
    )
    assert "ETH" in r_post10["state"]["positions"]  # soft exit deferred inside [T, T+25m]!
    assert "SOL" not in r_post10["state"]["positions"]  # protective hard_flip NEVER blocked!

    # At 08:30 UTC (past 25m blackout): ETH soft exit executes cleanly!
    r_post30 = cxd.run_cex_dex_paper_tick(
        state_dir=s_open,
        cfg=cfg,
        now_ms=t_0830,
        hl_quotes=hl_q_decay,
        cex_quotes_by_venue=cex_maps_decay,
        book_fetcher=fake_book,
    )
    assert "ETH" not in r_post30["state"]["positions"]

    # 4. Scheduler + CLI roundtrip for 9-CEX + blackouts + 1.5h streak spacing
    jobs = {j.name: j for j in scheduler.build_job_specs()}
    cxd_cmd = jobs["cex_dex_paper"].build_command(Path("/app"), tmp_path, False)
    assert "--enabled-cex-venues" in cxd_cmd and "okx,bybit,binance,gate,bitget,mexc,kraken_futures,deribit_usdc,phemex" in cxd_cmd
    assert "--cex-entry-blackout-min" in cxd_cmd and "15.0" in cxd_cmd
    assert "--cex-soft-exit-blackout-min" in cxd_cmd and "25.0" in cxd_cmd
    assert "--min-streak-spacing-hours" in cxd_cmd and "1.35" in cxd_cmd

    cap_cxd: dict[str, Any] = {}

    def fake_cxd(_client: Any, *, state_dir: Path, cfg: cxd.CexDexPaperConfig, exit_only: bool) -> dict[str, Any]:
        cap_cxd["cfg"] = cfg
        return {"status": "ok", "state": {"equity_usd": 100_000.0, "positions": {}}}

    monkeypatch.setattr(cxd, "run_cex_dex_paper_tick", fake_cxd)
    res_cxd_cli = CliRunner().invoke(cex_cli.app, cxd_cmd[2:])
    assert res_cxd_cli.exit_code == 0, res_cxd_cli.output
    assert cap_cxd["cfg"].enabled_cex_venues == ("okx", "bybit", "binance", "gate", "bitget", "mexc", "kraken_futures", "deribit_usdc", "phemex")
    assert cap_cxd["cfg"].cex_entry_blackout_min == pytest.approx(15.0)
    assert cap_cxd["cfg"].cex_soft_exit_blackout_min == pytest.approx(25.0)
    assert cap_cxd["cfg"].min_streak_spacing_hours == pytest.approx(1.35)
    assert cap_cxd["cfg"].cex_taker_fee_bps_for("bitget") == pytest.approx(6.0)
    assert cap_cxd["cfg"].cex_taker_fee_bps_for("gate") == pytest.approx(5.0)
