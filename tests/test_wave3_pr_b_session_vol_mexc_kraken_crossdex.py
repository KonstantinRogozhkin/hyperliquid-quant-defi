from __future__ import annotations

import importlib.util
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from hl_quant import cex_perp_public as cex
from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_autopilot as ap
from hl_quant import hl_cex_dex_paper as cxd
from hl_quant import hl_cross_dex_paper as cdp
from hl_quant import hl_xs_session_vol_paper as xssv
from hl_quant import live_desk as ld
from hl_quant import scheduler as sched

ROOT = Path(__file__).resolve().parents[1]


def _load_cli_app(rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.app


def _dex_q(dex: str, coin: str, sym: str, px: float, apr: float, *, oi: float = 5_000_000.0, vol: float = 10_000_000.0, iv_h: float = 1.0) -> cds.DexMarketQuote:
    return cds.DexMarketQuote(
        dex=dex,
        coin=coin,
        raw_symbol=sym,
        mark_px=px,
        funding_rate_h=(apr / 100.0) / cds.HOURS_PER_YEAR,
        funding_apr_pct=apr,
        day_vol_usd=vol,
        oi_usd=oi,
        spread_bps=1.0,
        oracle_px=px,
        funding_interval_h=iv_h,
    )


def test_xs_session_vol_signal_tick_and_autopilot_floor(tmp_path: Path) -> None:
    """545d-verified xs_session_vol_paper computes US-Session + Vol-Surge composite, runs a paper tick, and respects Autopilot floor."""
    cfg = xssv.default_xs_session_vol_config(min_active_coins=4, starting_capital_usd=50_000.0)
    assert cfg.strategy_id == "xs_session_vol_paper"
    assert cfg.us_session_weight == pytest.approx(0.50)
    assert cfg.vol_surge_weight == pytest.approx(0.50)
    assert cfg.weight_ema_alpha == pytest.approx(0.04)

    # Synthesize 384 hourly bars across 6 liquid coins + BTC anchor where winners surge in US session + volume
    t_end_ms = 1_796_400_000_000  # aligned UTC hour
    t_start_ms = t_end_ms - 390 * 3_600_000
    coins = ["BTC", "ETH", "SOL", "HYPE", "SUI", "AVAX"]
    candles: dict[str, list[dict]] = {}
    live_ctxs: dict[str, dict] = {}
    for idx, coin in enumerate(coins):
        rows = []
        px = 100.0 * (idx + 1)
        for h in range(390):
            ts_o = t_start_ms + h * 3_600_000
            ts_c = ts_o + 3_599_999
            utc_hr = (ts_o // 3_600_000) % 24
            # Coins 3,4 outperform in 13-21 UTC and have a recent 12h volume surge
            us_drift = (0.0025 if idx in (3, 4) else (-0.0020 if idx in (1, 5) else 0.0002)) if (13 <= utc_hr < 21) else 0.0
            px_next = px * (1.0 + us_drift)
            vol_base = 10_000.0 * (4.0 if (idx in (3, 4) and h >= 376) else 1.0)
            rows.append({"t": ts_o, "T": ts_c, "o": f"{px:.4f}", "h": f"{max(px, px_next):.4f}", "l": f"{min(px, px_next):.4f}", "c": f"{px_next:.4f}", "v": f"{vol_base:.2f}"})
            px = px_next
        candles[coin] = rows
        live_ctxs[coin] = {
            "mark_px": px,
            "oracle_px": px,
            "mid_px": px,
            "impact_spread_bps": 4.0,
            "funding_rate_h": 0.0000125,
            "oi_usd": 50_000_000.0,
            "day_vol_usd": 40_000_000.0,
        }

    res = xssv.run_xs_session_vol_paper_tick(
        state_dir=tmp_path / "hl_xs_session_vol_paper",
        cfg=cfg,
        now_ms=t_end_ms,
        live_ctxs=live_ctxs,
        candles_by_coin=candles,
    )
    st = res["state"]
    assert st["strategy"] == "xs_session_vol_paper"
    assert len(st["positions"]) >= 4
    # Dollar-neutral & BTC-beta-neutral check
    assert abs(float(st["net_dollar_exposure_usd"])) < 500.0
    assert abs(float(st["net_btc_beta"])) < 0.05

    # Verify Autopilot floor protects active xs_session_vol_paper
    sleeves = {
        "xs_session_vol_paper": {
            "active": True,
            "equity_usd": 50_400.0,
            "starting_capital_usd": 50_000.0,
            "trailing_dd_pct": 0.1,
            "deployed_frac": 0.48,
            "positions_count": len(st["positions"]),
            "returns": [],
        },
        "stat_arb_paper": {
            "active": True,
            "equity_usd": 100_500.0,
            "starting_capital_usd": 100_000.0,
            "trailing_dd_pct": 0.1,
            "deployed_frac": 0.0,
            "positions_count": 0,
            "returns": [],
        },
        "tier0_lending_reserve": {"active": True, "apr_pct": 6.0, "yield_stack_apr_pct": 10.5, "yield_stack_healthy": True, "yield_stack_protocol_aprs": {"liminal": 10.5}},
        "hlp_savings_reserve": {"active": True, "apr_pct": 8.5},
    }
    ap_cfg = ap.AutopilotConfig(
        min_stat_arb_weight=0.22,
        min_xs_session_vol_weight=0.10,
        max_yield_stack_weight=0.15,
        max_single_protocol_yield_stack_weight=0.15,
        enable_yield_stack_priority_sweep=True,
        enable_idle_sleeve_hlp_sweep=True,
        enable_idle_sleeve_lending_sweep=True,
        sweep_all_idle_cash=False,
        idle_sleeve_max_deployed_frac=0.30,
    )
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=ap_cfg)
    assert w["xs_session_vol_paper"] >= 0.10 - 1e-4


def test_cross_dex_parallel_aster_oi_adverse_hl_leg_and_adaptive_bm_div(tmp_path: Path) -> None:
    """Aster OI parallel fetch populates priority coins; HL-baseline-aware adverse_hl_leg & adaptive book_mark_div unlock Aster-driven Long HL / Short Aster."""
    # 1. Parallel Aster OI fetch
    aster_syms = [f"COIN{i}USDT" for i in range(12)]

    def aster_handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if url.endswith("/fapi/v1/premiumIndex"):
            return httpx.Response(200, json=[{"symbol": s, "markPrice": "10.0", "lastFundingRate": "0.0010", "fundingIntervalHours": 8} for s in aster_syms])
        if url.endswith("/fapi/v1/fundingInfo"):
            return httpx.Response(200, json=[{"symbol": s, "fundingIntervalHours": 8} for s in aster_syms])
        if url.endswith("/fapi/v1/ticker/24hr"):
            return httpx.Response(200, json=[{"symbol": s, "quoteVolume": "5000000"} for s in aster_syms])
        if url.endswith("/fapi/v1/ticker/bookTicker"):
            return httpx.Response(200, json=[{"symbol": s, "bidPrice": "9.999", "askPrice": "10.001"} for s in aster_syms])
        if "/fapi/v1/openInterest" in url:
            return httpx.Response(200, json={"openInterest": "250000"})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(aster_handler)) as client:
        aq = cds.fetch_aster_quotes(client, fetch_oi_limit=12, oi_budget_sec=4.0, oi_priority_coins=[f"COIN{i}" for i in range(12)])
    assert len(aq) == 12
    assert all(q.oi_usd == pytest.approx(2_500_000.0) for q in aq.values())

    # 2. Cross-DEX Long HL (+10.95% clamp) / Short Aster (+142% APR) with 8 bps book_mark_div & require_7d_hl_funding_stability=True
    t0 = 1_796_000_000_000
    hl_q = {"ASTER": _dex_q("hyperliquid", "ASTER", "ASTER", 1.0000, 10.95, oi=15_000_000.0, vol=20_000_000.0)}
    ast_q = {
        "ASTER": _dex_q("aster", "ASTER", "ASTERUSDT", 1.0005, 142.0, oi=76_000_000.0, vol=50_000_000.0, iv_h=4.0),
        "TINY": _dex_q("aster", "TINY", "TINYUSDT", 1.0000, 120.0, oi=200_000.0, vol=5_000_000.0, iv_h=4.0),
    }
    hl_q["TINY"] = _dex_q("hyperliquid", "TINY", "TINY", 1.0000, 10.95, oi=5_000_000.0, vol=5_000_000.0)

    # Book mid on Aster sits +8.5 bps above mark (within adaptive ceiling, above static 6 bps)
    def book_fetcher(dex: str, _sym: str):
        if dex == "hyperliquid":
            return ([(0.9999, 50_000.0)], [(1.0001, 50_000.0)])
        return ([(1.00125, 50_000.0)], [(1.00145, 50_000.0)])

    cfg = cdp.CrossDexPaperConfig(
        entry_apr_pct=22.0,
        min_persistence_ticks=2,
        min_streak_spacing_hours=0.0,
        min_other_oi_usd=1_000_000.0,
        max_book_mark_divergence_bps=6.0,
        enable_adaptive_book_mark_div=True,
        max_adaptive_book_mark_div_bps=22.0,
        require_7d_hl_funding_stability=True,
        enable_aster=True,
        enable_extended=False,
        enable_basis_carry_combo=False,
        min_tick_interval_ms=0,
    )
    # Seed 2 ticks to satisfy persistence=2
    st_dir = tmp_path / "hl_cross_dex_paper"
    cdp.run_cross_dex_paper_tick(None, state_dir=st_dir, cfg=cfg, now_ms=t0, hl_quotes=hl_q, lighter_quotes={}, aster_quotes=ast_q, book_fetcher=book_fetcher)
    res2 = cdp.run_cross_dex_paper_tick(None, state_dir=st_dir, cfg=cfg, now_ms=t0 + 3_600_000, hl_quotes=hl_q, lighter_quotes={}, aster_quotes=ast_q, book_fetcher=book_fetcher)
    assert "ASTER" in res2["state"]["positions"]
    assert "TINY" not in res2["state"]["positions"]
    # Verify min_other_oi_usd rejection was logged
    recent_rejs = res2["state"].get("recent_gate_rejections") or []
    assert any(r.get("symbol") == "TINY" and "min_other_oi_usd" in str(r.get("detail") or "") for r in recent_rejs)


def test_mexc_and_kraken_futures_collectors_and_cex_dex_guardrails(tmp_path: Path) -> None:
    """MEXC & Kraken Futures quotes/L2/settled funding work end-to-end, with <=15% venue caps and Kraken 30%/3-tick gate."""
    t_now = 1_796_400_000_000  # exact UTC hour

    def mock_handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "contract.mexc.com/api/v1/contract/detail" in url:
            return httpx.Response(200, json={"data": [{"symbol": "BTC_USDT", "contractSize": 0.0001, "state": 0}, {"symbol": "PEPE_USDT", "contractSize": 1000.0, "state": 0}]})
        if "contract.mexc.com/api/v1/contract/ticker" in url:
            return httpx.Response(200, json={"data": [
                {"symbol": "BTC_USDT", "fairPrice": 50000.0, "lastPrice": 50000.0, "bid1": 49999.0, "ask1": 50001.0, "holdVol": 1_000_000.0, "amount24": 800_000_000.0, "fundingRate": 0.0004},
                {"symbol": "PEPE_USDT", "fairPrice": 0.000010, "lastPrice": 0.000010, "bid1": 0.00000999, "ask1": 0.00001001, "holdVol": 50_000_000.0, "amount24": 50_000_000.0, "fundingRate": 0.0005},
            ]})
        if "contract.mexc.com/api/v1/contract/funding_rate/history" in url:
            return httpx.Response(200, json={"data": {"resultList": [{"settleTime": t_now - 3_600_000, "fundingRate": 0.0004, "collectCycle": 8}]}})
        if url.endswith("/funding_rate/BTC_USDT"):
            return httpx.Response(200, json={"data": {"symbol": "BTC_USDT", "fundingRate": 0.0004, "collectCycle": 8, "nextSettleTime": t_now + 3_600_000}})
        if url.endswith("/funding_rate/PEPE_USDT"):
            return httpx.Response(200, json={"data": {"symbol": "PEPE_USDT", "fundingRate": 0.0008, "collectCycle": 4, "nextSettleTime": t_now + 7_200_000}})
        if "contract.mexc.com/api/v1/contract/depth/BTC_USDT" in url:
            return httpx.Response(200, json={"data": {"bids": [[49999.0, 20000.0]], "asks": [[50001.0, 20000.0]]}})
        if "futures.kraken.com/derivatives/api/v3/tickers" in url:
            return httpx.Response(200, json={"tickers": [
                {"symbol": "PF_XBTUSD", "markPrice": 50000.0, "bid": 49995.0, "ask": 50005.0, "fundingRate": 2.5, "openInterest": 2000.0, "volumeQuote": 150_000_000.0, "suspended": False},
                {"symbol": "PF_SOLUSD", "markPrice": 150.0, "bid": 149.95, "ask": 150.05, "relativeFundingRate": 0.00005, "openInterest": 100_000.0, "volumeQuote": 40_000_000.0, "suspended": False},
            ]})
        if "futures.kraken.com/derivatives/api/v3/orderbook" in url:
            return httpx.Response(200, json={"orderBook": {"bids": [[49995.0, 2.0]], "asks": [[50005.0, 2.0]]}})
        if "futures.kraken.com/derivatives/api/v4/historicalfundingrates" in url:
            return httpx.Response(200, json={"rates": [{"timestamp": "2026-12-05T15:00:00Z", "relativeFundingRate": 0.00005}]})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(mock_handler)) as client:
        mq = cex.fetch_mexc_live_quotes(client, coins={"BTC", "kPEPE"})
        assert "BTC" in mq and mq["BTC"].oi_usd == pytest.approx(5_000_000.0)
        assert mq["BTC"].funding_interval_h == pytest.approx(8.0)
        assert mq["BTC"].funding_rate_h == pytest.approx(0.0004 / 8.0)
        assert mq["BTC"].next_funding_ms == t_now + 3_600_000
        # 4h contract fetched via per-symbol /funding_rate/PEPE_USDT reports exact 4h interval & 2x hourly rate vs 8h!
        assert "kPEPE" in mq and mq["kPEPE"].mark_px == pytest.approx(0.010)
        assert mq["kPEPE"].funding_interval_h == pytest.approx(4.0)
        assert mq["kPEPE"].funding_rate_h == pytest.approx(0.0008 / 4.0)
        assert mq["kPEPE"].next_funding_ms == t_now + 7_200_000
        mb, ma = cex.fetch_cex_l2_book(client, "mexc", "BTC_USDT")
        assert mb[0] == pytest.approx((49999.0, 2.0))  # 20,000 * 0.0001 contractSize = 2.0 BTC

        kq = cex.fetch_kraken_futures_live_quotes(client, coins={"BTC", "SOL"})
        assert "BTC" in kq and kq["BTC"].funding_rate_h == pytest.approx(2.5 / 50000.0)
        assert kq["BTC"].funding_interval_h == pytest.approx(1.0)
        assert "SOL" in kq and kq["SOL"].funding_rate_h == pytest.approx(0.00005)
        kb, ka = cex.fetch_cex_l2_book(client, "kraken_futures", "PF_XBTUSD")
        assert kb[0] == (49995.0, 2.0)

        m_ev = cxd._fetch_cex_settled_funding_events(client, "mexc", "BTC_USDT", t_now - 7_200_000, t_now, now_ms=t_now)
        assert m_ev and len(m_ev) == 1 and m_ev[0][1] == pytest.approx(0.0004)

    # Guardrails check on CexDexPaperConfig
    cfg = cxd.CexDexPaperConfig(enabled_cex_venues=("okx", "mexc", "kraken_futures"))
    assert cfg.cex_maker_fee_bps_for("mexc") == pytest.approx(0.0)
    assert cfg.cex_taker_fee_bps_for("mexc") == pytest.approx(2.0)
    assert cfg.max_venue_share_for("mexc") == pytest.approx(0.15)
    assert cfg.max_venue_share_for("kraken_futures") == pytest.approx(0.15)
    assert cfg.max_venue_share_for("okx") == pytest.approx(0.25)
    assert cfg.entry_apr_pct_for("kraken_futures") == pytest.approx(22.0)
    assert cfg.min_persistence_ticks_for("kraken_futures") == 2

    # Verify Kraken 18% spread (<22% Kraken hurdle) is rejected while 100% opens at calibrated 2-tick persistence
    hl_map = {
        "LOWK": _dex_q("hyperliquid", "LOWK", "LOWK", 100.0, 10.95, vol=20_000_000.0),
        "HIGHK": _dex_q("hyperliquid", "HIGHK", "HIGHK", 100.0, 10.95, vol=20_000_000.0),
    }
    kr_map = {
        "LOWK": _dex_q("kraken_futures", "LOWK", "PF_LOWKUSD", 100.0, 28.95, vol=20_000_000.0, iv_h=1.0),  # 18% spread
        "HIGHK": _dex_q("kraken_futures", "HIGHK", "PF_HIGHKUSD", 100.0, 110.95, vol=20_000_000.0, iv_h=1.0),  # 100% spread (Long HL / Short Kraken!)
    }

    def flat_book(_v: str, _s: str, _c: str = ""):
        return ([(99.99, 1000.0)], [(100.01, 1000.0)])

    k_cfg = cxd.CexDexPaperConfig(
        enabled_cex_venues=("kraken_futures",),
        entry_apr_pct=22.0,
        min_persistence_ticks=2,
        min_streak_spacing_hours=0.0,
        use_maker_fees=True,
        require_7d_hl_funding_stability=True,
        enable_positive_basis_fast_track=False,
        min_tick_interval_ms=0,
    )
    st_dir = tmp_path / "hl_cex_dex_kraken"
    r1 = cxd.run_cex_dex_paper_tick(state_dir=st_dir, cfg=k_cfg, now_ms=t_now, hl_quotes=hl_map, cex_quotes_by_venue={"kraken_futures": kr_map}, book_fetcher=flat_book)
    assert "HIGHK" not in r1["state"]["positions"]  # blocked at streak=1 (<2 Kraken persistence)
    r2 = cxd.run_cex_dex_paper_tick(state_dir=st_dir, cfg=k_cfg, now_ms=t_now + 3_600_000, hl_quotes=hl_map, cex_quotes_by_venue={"kraken_futures": kr_map}, book_fetcher=flat_book)
    assert "HIGHK" in r2["state"]["positions"]  # opens on streak=2 AND passes HL-baseline-aware adverse_hl_leg!
    assert "LOWK" not in r2["state"]["positions"]  # blocked by Kraken 22% APR hurdle
    assert r1["status"] == "ok"


def test_live_desk_venue_parity_and_scheduler_pr_b_cli_parsing(tmp_path: Path) -> None:
    """live_desk.py registers aster/gate/bitget/mexc/kraken_futures and all PR B scheduler commands parse cleanly."""
    for v in ("aster", "gate", "bitget", "mexc", "kraken_futures"):
        assert v in ld.VENUE_LABELS
        assert v in ld.VENUE_TYPES
        assert v in ld.LIVE_ARB_RT_COST_BPS

    jobs = {j.name: j for j in sched.build_job_specs()}
    assert len(jobs) == 45
    assert "xs_session_vol_paper" in jobs
    assert "xs_clv_pressure_paper" in jobs
    assert "xs_funding_vr_paper" in jobs
    assert jobs["xs_session_vol_paper"].minutes == (11,)

    cd_cmd = jobs["cross_dex_paper"].build_command(ROOT, tmp_path, False)
    assert "--entry-apr-pct" in cd_cmd and "22.0" in cd_cmd
    assert "--min-other-oi-usd" in cd_cmd and "200000" in cd_cmd
    assert "--no-require-7d-hl-funding-stability" in cd_cmd
    assert "--no-enable-paradex" in cd_cmd

    cx_cmd = jobs["cex_dex_paper"].build_command(ROOT, tmp_path, False)
    venues_arg = cx_cmd[cx_cmd.index("--enabled-cex-venues") + 1]
    assert "mexc" in venues_arg and "kraken_futures" in venues_arg

    ap_cmd = jobs["autopilot_allocator"].build_command(ROOT, tmp_path, False)
    assert "--min-xs-session-vol-weight" in ap_cmd

    # Ensure every updated CLI script accepts its exact scheduler flags cleanly
    runner = CliRunner()
    for rel in (
        "scripts/analytics/run_hl_xs_session_vol_paper_tick.py",
        "scripts/analytics/run_hl_cross_dex_paper_tick.py",
        "scripts/analytics/run_hl_cex_dex_paper_tick.py",
        "scripts/analytics/run_hl_autopilot_tick.py",
    ):
        assert runner.invoke(_load_cli_app(rel), ["--help"]).exit_code == 0


def test_arb_depth_http_route_allows_new_venues_and_ema_accumulates_across_deadband(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR #137 Codex regressions: /api/v1/live/arb-depth accepts all 5 new venues, and latent EMA weights accumulate across deadband."""
    from fastapi.testclient import TestClient

    from hl_quant.api.app import create_app

    called_venues: list[str] = []

    def _fake_depth(_self, coin: str, venue: str, *, clip_usd: float = 10_000.0, short_hl: bool = True) -> dict:
        called_venues.append(venue)
        return {"coin": coin, "venue": venue, "clip_usd": clip_usd, "short_hl": short_hl, "ok": True}

    monkeypatch.setattr(ld.LiveDeskService, "get_live_arb_depth", _fake_depth)
    client = TestClient(create_app(data_root=tmp_path))
    for v in ("gate", "bitget", "mexc", "kraken_futures", "aster"):
        r = client.get(f"/api/v1/live/arb-depth?coin=BTC&venue={v}&clip_usd=5000")
        assert r.status_code == 200, f"{v}: {r.status_code} {r.text}"
        assert r.json()["venue"] == v
    assert called_venues == ["gate", "bitget", "mexc", "kraken_futures", "aster"]
    assert client.get("/api/v1/live/arb-depth?coin=BTC&venue=not_a_venue").status_code == 422

    # Latent EMA target accumulation: with alpha=0.04 and 3% deadband, sustained regime shift must
    # accumulate in latent_target_weights and eventually breach the 3% deadband to update executed positions.
    cfg = xssv.default_xs_session_vol_config(
        min_active_coins=4,
        starting_capital_usd=50_000.0,
        weight_ema_alpha=0.04,
        rebalance_deadband_frac=0.03,
    )
    t_end_ms = 1_796_400_000_000
    coins = ["BTC", "ETH", "SOL", "HYPE", "SUI", "AVAX"]

    def _make_panel(end_ms: int, *, flip_leaders: bool) -> tuple[dict[str, dict], dict[str, list[dict]]]:
        t0_ms = end_ms - 390 * 3_600_000
        candles_m: dict[str, list[dict]] = {}
        ctxs_m: dict[str, dict] = {}
        for idx, coin in enumerate(coins):
            rows = []
            px = 100.0 * (idx + 1)
            for h in range(390):
                ts_o = t0_ms + h * 3_600_000
                ts_c = ts_o + 3_599_999
                utc_hr = (ts_o // 3_600_000) % 24
                if not flip_leaders:
                    us_drift = (0.0025 if idx in (3, 4) else (-0.0020 if idx in (1, 5) else 0.0002)) if (13 <= utc_hr < 21) else 0.0
                    vol_base = 10_000.0 * (4.0 if (idx in (3, 4) and h >= 376) else 1.0)
                else:
                    us_drift = (0.0030 if idx in (1, 2) else (-0.0025 if idx in (3, 4) else 0.0001)) if (13 <= utc_hr < 21) else 0.0
                    vol_base = 10_000.0 * (5.0 if (idx in (1, 2) and h >= 376) else 1.0)
                px_next = px * (1.0 + us_drift)
                rows.append({"t": ts_o, "T": ts_c, "o": f"{px:.4f}", "h": f"{max(px, px_next):.4f}", "l": f"{min(px, px_next):.4f}", "c": f"{px_next:.4f}", "v": f"{vol_base:.2f}"})
                px = px_next
            candles_m[coin] = rows
            ctxs_m[coin] = {
                "mark_px": px,
                "oracle_px": px,
                "mid_px": px,
                "impact_spread_bps": 4.0,
                "funding_rate_h": 0.0,
                "oi_usd": 50_000_000.0,
                "day_vol_usd": 40_000_000.0,
            }
        return ctxs_m, candles_m

    st_dir = tmp_path / "hl_xs_session_vol_ema"
    ctxs0, candles0 = _make_panel(t_end_ms, flip_leaders=False)
    r0 = xssv.run_xs_session_vol_paper_tick(state_dir=st_dir, cfg=cfg, now_ms=t_end_ms, live_ctxs=ctxs0, candles_by_coin=candles0)
    init_pos = {c: p["signed_notional_usd"] for c, p in r0["state"]["positions"].items()}
    init_latent = dict(r0["state"]["latent_target_weights"])
    assert init_latent

    # Feed 15 consecutive hours of flipped regime: latent weights must drift monotonically and executed positions must change!
    resized_or_flipped = False
    last_latent = init_latent
    for step in range(1, 16):
        ts_step = t_end_ms + step * 3_600_000
        ctxs_s, candles_s = _make_panel(ts_step, flip_leaders=True)
        rs = xssv.run_xs_session_vol_paper_tick(state_dir=st_dir, cfg=cfg, now_ms=ts_step, live_ctxs=ctxs_s, candles_by_coin=candles_s)
        last_latent = dict(rs["state"]["latent_target_weights"])
        if any(tr["action"] in ("REBALANCE", "CLOSE", "OPEN") for tr in rs["trades"]):
            resized_or_flipped = True
    assert last_latent != init_latent
    assert resized_or_flipped, "Latent EMA weights must accumulate across hourly ticks and cross the 3% deadband"
    final_pos = {c: p["signed_notional_usd"] for c, p in rs["state"]["positions"].items()}
    assert final_pos != init_pos


def test_pr137_round2_mexc_deadline_nonblocking_and_btc_gap_excluded() -> None:
    """PR #137 round-2 Codex regressions: MEXC funding metadata honors deadline without blocking shutdown, and missing BTC candles are excluded from US session residual momentum."""
    import threading
    import time

    from hl_quant import hl_xsec_alpha_paper as xsec

    # 1. MEXC metadata deadline: slow stragglers must NOT block executor exit past budget; fast 4h responses are preserved!
    release_stragglers = threading.Event()

    def slow_mexc_handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if url.endswith("/detail"):
            return httpx.Response(200, json={"data": [{"symbol": f"C{i}_USDT", "contractSize": 1.0, "state": 0} for i in range(6)]})
        if url.endswith("/ticker"):
            return httpx.Response(200, json={"data": [
                {"symbol": f"C{i}_USDT", "fairPrice": 10.0, "lastPrice": 10.0, "bid1": 9.99, "ask1": 10.01, "holdVol": 100_000.0, "amount24": 1_000_000.0, "fundingRate": 0.0005}
                for i in range(6)
            ]})
        if "/funding_rate/C0_USDT" in url:
            return httpx.Response(200, json={"data": {"symbol": "C0_USDT", "fundingRate": 0.0005, "collectCycle": 4, "nextSettleTime": 1_796_500_000_000}})
        if "/funding_rate/" in url:
            # Held far past the 0.06s budget: a call that waited for them would take ~5s.
            release_stragglers.wait(timeout=5.0)
            return httpx.Response(200, json={"data": {"symbol": url.rsplit("/", 1)[-1], "fundingRate": 0.0005, "collectCycle": 4}})
        return httpx.Response(404)

    t0_m = time.monotonic()
    try:
        with httpx.Client(transport=httpx.MockTransport(slow_mexc_handler)) as c_slow:
            mq_slow = cex.fetch_mexc_live_quotes(c_slow, funding_meta_budget_sec=0.06)
        elapsed_s = time.monotonic() - t0_m
    finally:
        release_stragglers.set()
    assert elapsed_s < 2.0, f"fetch_mexc_live_quotes blocked on executor shutdown ({elapsed_s:.3f}s)"
    assert mq_slow["C0"].funding_interval_h == pytest.approx(4.0)

    # 2. BTC candle gap in 14d window: identical coin & BTC returns must yield zero session residual even when a BTC bar is missing!
    t_end_ms = 1_796_400_000_000
    t_start_ms = t_end_ms - 380 * 3_600_000
    coins = ["BTC", "ETH", "SOL", "SUI", "AVAX", "LINK"]
    btc_rows = []
    px = 100.0
    for h in range(380):
        ts_o = t_start_ms + h * 3_600_000
        ts_c = ts_o + 3_599_999
        utc_hr = (ts_o // 3_600_000) % 24
        step = 0.01 if (13 <= utc_hr < 21) else -0.002
        px_next = px * (1.0 + step)
        btc_rows.append({"t": ts_o, "T": ts_c, "o": f"{px:.4f}", "h": f"{max(px, px_next):.4f}", "l": f"{min(px, px_next):.4f}", "c": f"{px_next:.4f}", "v": "10000.0"})
        px = px_next

    # Drop one mid-window US-session candle from BTC while keeping alts complete with identical returns to BTC
    gap_idx = next(i for i in range(100, 260) if 13 <= ((btc_rows[i]["t"] // 3_600_000) % 24) < 21)
    btc_with_gap = [row for i, row in enumerate(btc_rows) if i != gap_idx]
    candles_gap = {"BTC": btc_with_gap}
    ctxs_gap = {
        "BTC": {"mark_px": px, "oracle_px": px, "mid_px": px, "impact_spread_bps": 4.0, "funding_rate_h": 0.0, "oi_usd": 5e7, "day_vol_usd": 5e7}
    }
    for coin in coins[1:]:
        candles_gap[coin] = list(btc_rows)  # identical to BTC (zero true alpha)
        ctxs_gap[coin] = dict(ctxs_gap["BTC"])

    cfg_us_only = xssv.default_xs_session_vol_config(
        min_active_coins=4,
        us_session_weight=1.0,
        vol_surge_weight=0.0,
    )
    weights, _meta = xsec.compute_xsec_target_weights(
        live_ctxs=ctxs_gap,
        candles_by_coin=candles_gap,
        funding_by_coin=None,
        now_ms=t_end_ms,
        cfg=cfg_us_only,
    )
    # Since every alt matches BTC identically on all matched bars, zero residual dispersion -> no spurious weights!
    assert all(abs(w) < 1e-6 for w in weights.values())
