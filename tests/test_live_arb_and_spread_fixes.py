"""Regression tests for live_desk, position_spread, live_arb_history, cex_dex, cross_dex & nginx fixes.

Covers:
- H1: TTL cache timestamps captured after slow fan-out / upstream fetch in LiveDeskService.
- H2: Directional signed funding spread & payback guard (None on non-positive carry) in get_live_arb_depth.
- H3: Phemex kline limit=500 and funding history `.{raw_symbol}FR8H` symbol mapping.
- M1: Non-finite (NaN/Inf) rejection in live_desk + Cache-Control: no-store in docker/nginx.conf.
- M4: Candle venue coverage (cex_dex_paper, cross_dex_paper aster/dydx/lighter + persisted ids),
      autopilot active reserve validation, _get_live_ticks basis sign flip, Bitget/MEXC/Phemex
      funding history pagination, and _basis_stats < 2 historical points guard.
- C2: exit_only=True preserves spread_streaks and combo_streaks in hl_cross_dex_paper.
- L2: INTERVAL_MISMATCH checks both legs' funding intervals across cross-venue pairs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_cex_dex_paper as cxd
from hl_quant import hl_cross_dex_paper as xdp
from hl_quant import hl_live_arb_history as arb_hist
from hl_quant import hl_position_spread as ps
from hl_quant import live_desk as ld
from hl_quant.api.app import create_app

ROOT = Path(__file__).resolve().parents[1]
HOUR_MS = 3_600_000


def _q(
    venue: str,
    coin: str,
    raw_symbol: str,
    mark_px: float,
    funding_apr_pct: float,
    *,
    interval_h: float = 1.0,
    day_vol_usd: float = 20_000_000.0,
    oi_usd: float = 10_000_000.0,
    spread_bps: float | None = 1.0,
) -> cds.DexMarketQuote:
    return cds.DexMarketQuote(
        dex=venue,
        coin=coin,
        raw_symbol=raw_symbol,
        mark_px=mark_px,
        funding_rate_h=funding_apr_pct / 100.0 / 8760.0,
        funding_apr_pct=funding_apr_pct,
        day_vol_usd=day_vol_usd,
        oi_usd=oi_usd,
        spread_bps=spread_bps,
        oracle_px=mark_px,
        funding_interval_h=interval_h,
    )


# --------------------------------------------------------------------------- H1: Fresh post-fetch monotonic timestamps


def test_h1_live_account_cache_uses_post_fetch_monotonic_timestamp(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = {"t": 100.0}
    calls = {"ch": 0}
    monkeypatch.setattr(ld.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(ld, "live_cache_ttl_s", lambda: 4.0)

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        req_type = body.get("type")
        if req_type == "clearinghouseState":
            calls["ch"] += 1
            clock["t"] += 4.5  # Exceeds 4.0s TTL while in-flight
            return httpx.Response(
                200,
                json={
                    "marginSummary": {"accountValue": "1000.0", "totalMarginUsed": "0.0", "totalNtlPos": "0.0"},
                    "crossMaintenanceMarginUsed": "0.0",
                    "withdrawable": "1000.0",
                    "assetPositions": [],
                },
            )
        if req_type == "spotClearinghouseState":
            return httpx.Response(200, json={"balances": [{"coin": "USDC", "total": "1000.0", "hold": "0.0"}]})
        if req_type == "metaAndAssetCtxs":
            return httpx.Response(200, json=[{"universe": []}, []])
        if req_type == "userAbstraction":
            return httpx.Response(200, json="default")
        return httpx.Response(200, json=[])

    svc = ld.LiveDeskService(http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    addr = "0x1111111111111111111111111111111111111111"
    r1 = svc.get_live_account(addr, network="mainnet")
    assert r1["cache_hit"] is False
    assert calls["ch"] == 1

    clock["t"] += 0.5  # 0.5s after completion (< 4.0s TTL)
    r2 = svc.get_live_account(addr, network="mainnet")
    assert r2["cache_hit"] is True
    assert r2["cache_age_s"] == pytest.approx(0.5, abs=0.05)
    assert calls["ch"] == 1


def test_h1_live_arb_spreads_depth_and_history_caches_use_post_fetch_timestamp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = {"t": 200.0}
    monkeypatch.setattr(ld.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(ld, "live_cache_ttl_s", lambda: 4.0)

    hl_q = {"BTC": _q("hyperliquid", "BTC", "BTC", 95_000.0, 80.0)}
    bin_q = {"BTC": _q("binance", "BTC", "BTCUSDT", 95_000.0, 10.0, interval_h=8.0)}
    counts = {"hl": 0, "book": 0, "hist": 0}

    def slow_hl(_c: Any) -> dict[str, cds.DexMarketQuote]:
        counts["hl"] += 1
        clock["t"] += 4.5  # Exceeds 4.0s spreads TTL during fan-out
        return hl_q

    monkeypatch.setattr(cds, "fetch_hyperliquid_quotes", slow_hl)
    monkeypatch.setattr("hl_quant.cex_perp_public.fetch_binance_live_quotes", lambda _c: bin_q)
    for fn in (
        "fetch_bybit_live_quotes",
        "fetch_okx_live_quotes",
        "fetch_gate_live_quotes",
        "fetch_bitget_live_quotes",
        "fetch_mexc_live_quotes",
        "fetch_kraken_futures_live_quotes",
        "fetch_deribit_usdc_live_quotes",
        "fetch_phemex_live_quotes",
    ):
        monkeypatch.setattr(f"hl_quant.cex_perp_public.{fn}", lambda _c, **_kw: {})
    for fn in (
        "fetch_lighter_quotes",
        "fetch_extended_quotes",
        "fetch_aster_quotes",
        "fetch_dydx_quotes",
        "fetch_paradex_quotes",
        "fetch_variational_quotes",
        "fetch_grvt_quotes",
    ):
        monkeypatch.setattr(cds, fn, lambda _c: {})

    svc = ld.LiveDeskService(http_client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={}))))

    # 1. get_live_arb_spreads: post-fanout cache must hit at +1.0s
    sp1 = svc.get_live_arb_spreads(min_day_vol_usd=0.0)
    assert sp1["cache_hit"] is False
    assert counts["hl"] == 1
    assert svc._venue_cache["hyperliquid"][0] >= 204.5

    clock["t"] += 1.0
    sp2 = svc.get_live_arb_spreads(min_day_vol_usd=0.0)
    assert sp2["cache_hit"] is True
    assert sp2["cache_age_s"] == pytest.approx(1.0, abs=0.05)
    assert counts["hl"] == 1

    # 2. get_live_arb_depth: slow L2 fetch (> 2.0s TTL) must still cache fresh at completion
    def slow_dex_book(_c: Any, _v: str, _s: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        counts["book"] += 1
        clock["t"] += 2.5
        return ([(94_995.0, 10.0)], [(95_005.0, 10.0)])

    monkeypatch.setattr(cds, "fetch_dex_l2_book", slow_dex_book)
    monkeypatch.setattr(
        "hl_quant.cex_perp_public.fetch_cex_l2_book",
        lambda _c, _v, _s, **_kw: ([(94_995.0, 10.0)], [(95_005.0, 10.0)]),
    )
    svc.get_live_arb_depth("BTC", "binance", clip_usd=10_000.0, short_hl=True)
    assert counts["book"] == 1
    clock["t"] += 0.5
    svc.get_live_arb_depth("BTC", "binance", clip_usd=10_000.0, short_hl=True)
    assert counts["book"] == 1

    # 3. get_live_arb_history: slow build (> 120s TTL) must still cache fresh at completion
    def slow_hist(**kwargs: Any) -> dict[str, Any]:
        counts["hist"] += 1
        clock["t"] += 125.0
        return {"coin": kwargs["coin"], "venue": kwargs["venue_key"], "points": [], "funding": [], "stats": {}}

    monkeypatch.setattr(arb_hist, "build_live_arb_history_payload", slow_hist)
    svc.get_live_arb_history("BTC", "binance", short_hl=True)
    assert counts["hist"] == 1
    clock["t"] += 10.0
    svc.get_live_arb_history("BTC", "binance", short_hl=True)
    assert counts["hist"] == 1


# --------------------------------------------------------------------------- H2: Directional signed spread in arb-depth


def test_h2_arb_depth_signed_spread_and_negative_carry_returns_none_payback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hl_q = {"SOL": _q("hyperliquid", "SOL", "SOL", 100.0, 100.0)}
    bin_q = {"SOL": _q("binance", "SOL", "SOLUSDT", 100.0, 10.0, interval_h=8.0)}
    monkeypatch.setattr(cds, "fetch_hyperliquid_quotes", lambda _c: hl_q)
    monkeypatch.setattr("hl_quant.cex_perp_public.fetch_binance_live_quotes", lambda _c: bin_q)
    monkeypatch.setattr(cds, "fetch_dex_l2_book", lambda _c, _d, _s: ([(99.99, 10_000.0)], [(100.01, 10_000.0)]))
    monkeypatch.setattr(
        "hl_quant.cex_perp_public.fetch_cex_l2_book",
        lambda _c, _v, _s, **_kw: ([(99.99, 10_000.0)], [(100.01, 10_000.0)]),
    )

    svc = ld.LiveDeskService(http_client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={}))))

    # Positive carry direction: Short HL (+100%) / Long Binance (+10%) => +90% APR
    pos_res = svc.get_live_arb_depth("SOL", "binance", clip_usd=10_000.0, short_hl=True)
    assert pos_res["spread_apr_pct"] == pytest.approx(90.0)
    assert all(c["net_payback_maker_h"] is not None and c["net_payback_maker_h"] > 0.0 for c in pos_res["clips"])
    assert all(c["net_payback_taker_h"] is not None and c["net_payback_taker_h"] > 0.0 for c in pos_res["clips"])

    # Opposite (negative carry) direction: Long HL (+100%) / Short Binance (+10%) => -90% APR, None payback
    neg_res = svc.get_live_arb_depth("SOL", "binance", clip_usd=10_000.0, short_hl=False)
    assert neg_res["spread_apr_pct"] == pytest.approx(-90.0)
    assert all(c["net_payback_maker_h"] is None for c in neg_res["clips"])
    assert all(c["net_payback_taker_h"] is None for c in neg_res["clips"])

    # Zero carry spread => 0.0 APR, None payback
    flat_hl = {"ETH": _q("hyperliquid", "ETH", "ETH", 3000.0, 20.0)}
    flat_bin = {"ETH": _q("binance", "ETH", "ETHUSDT", 3000.0, 20.0, interval_h=8.0)}
    monkeypatch.setattr(cds, "fetch_hyperliquid_quotes", lambda _c: flat_hl)
    monkeypatch.setattr("hl_quant.cex_perp_public.fetch_binance_live_quotes", lambda _c: flat_bin)
    svc._venue_cache.clear()
    zero_res = svc.get_live_arb_depth("ETH", "binance", clip_usd=10_000.0, short_hl=True)
    assert zero_res["spread_apr_pct"] == pytest.approx(0.0)
    assert all(c["net_payback_maker_h"] is None and c["net_payback_taker_h"] is None for c in zero_res["clips"])


# --------------------------------------------------------------------------- H3: Phemex limit=500 & .SYMBOLFR8H


def test_h3_phemex_closes_uses_valid_limit_500() -> None:
    seen_params: list[dict[str, str]] = []
    t_now = 1_796_436_000_000
    t_bar = ps._hour(t_now) - HOUR_MS

    def handler(req: httpx.Request) -> httpx.Response:
        seen_params.append(dict(req.url.params))
        return httpx.Response(
            200,
            json={"data": {"rows": [[t_bar // 1000, 3600, 10.0, 10.0, 11.0, 9.5, 10.5, 100.0]]}},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        closes = ps._phemex_closes(client, "INJUSDT", t_bar - 2 * HOUR_MS, t_now)
    assert seen_params and seen_params[0]["limit"] == "500"
    assert int(seen_params[0]["limit"]) in {5, 10, 50, 100, 500, 1000}
    assert closes == {t_bar: 10.5}


def test_h3_phemex_funding_history_maps_raw_symbol_to_fr8h() -> None:
    seen_symbols: list[str] = []
    t_now = 1_796_436_000_000

    def handler(req: httpx.Request) -> httpx.Response:
        seen_symbols.append(str(req.url.params.get("symbol") or ""))
        return httpx.Response(
            200,
            json={"data": {"rows": [{"fundingTime": t_now - HOUR_MS, "fundingRate": "0.0002"}]}},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        for raw, expected in [
            ("INJUSDT", ".INJUSDTFR8H"),
            (".INJUSDTFR8H", ".INJUSDTFR8H"),
            ("BTCUSDTFR8H", ".BTCUSDTFR8H"),
            (".BTCUSDTFR1H", ".BTCUSDTFR1H"),
        ]:
            ev = cxd._fetch_cex_settled_funding_events(
                client, "phemex", raw, t_now - 2 * HOUR_MS, t_now, now_ms=t_now
            )
            assert ev == [(t_now - HOUR_MS, 0.0002)]
            assert seen_symbols[-1] == expected


# --------------------------------------------------------------------------- M1: NaN/Inf validation & nginx Cache-Control


def test_m1_live_desk_rejects_nan_and_inf_numeric_inputs() -> None:
    svc = ld.LiveDeskService(http_client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={}))))

    for bad_clip in (float("nan"), float("inf"), float("-inf"), 0.0, -500.0):
        with pytest.raises(ValueError, match="clip_usd"):
            svc.get_live_arb_depth("BTC", "binance", clip_usd=bad_clip)

    for bad_vol in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="min_day_vol_usd"):
            svc.get_live_arb_spreads(min_day_vol_usd=bad_vol)

    for bad_oi in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="min_oi_usd"):
            svc.get_live_arb_spreads(min_oi_usd=bad_oi)


def test_m1_nginx_conf_cache_control_no_store_and_security_headers() -> None:
    nginx_conf = (ROOT / "docker" / "nginx.conf").read_text(encoding="utf-8")

    for loc in (
        "location = /nginx-health",
        "location = /healthz",
        "location = /metrics",
        "location = /build-info.json",
        "location = /index.html",
        "location ~ ^/api/docs(/oauth2-redirect)?$",
        "location /api/",
    ):
        _, sep, after = nginx_conf.partition(loc)
        assert sep, f"Missing location block: {loc}"
        block = after.split("}", 1)[0]
        assert 'add_header Cache-Control "no-store" always;' in block, loc
        assert 'add_header X-Content-Type-Options "nosniff" always;' in block, loc
        assert 'add_header X-Frame-Options "SAMEORIGIN" always;' in block, loc
        assert 'add_header Referrer-Policy "strict-origin-when-cross-origin" always;' in block, loc
        assert "add_header Content-Security-Policy" in block, loc
        assert "add_header Permissions-Policy" in block, loc

    _, _, api_after = nginx_conf.partition("location /api/")
    api_block = api_after.split("}", 1)[0]
    assert "proxy_set_header X-Forwarded-Host $http_host;" in api_block
    assert "limit_req zone=hl_api burst=30 nodelay;" in api_block
    assert "proxy_hide_header Cache-Control;" in api_block

    _, _, assets_after = nginx_conf.partition("location /assets/")
    assets_block = assets_after.split("}", 1)[0]
    # Without "always": the year-long immutable header must not stick to a 404 of a missing chunk.
    assert 'add_header Cache-Control "public, max-age=31536000, immutable";' in assets_block


# --------------------------------------------------------------------------- M4: Candles, autopilot, ticks, pagination, basis_stats


def test_m4_cex_dex_position_spread_supports_all_candle_venues() -> None:
    for venue, raw_sym in [
        ("gate", "SOL_USDT"),
        ("bitget", "SOLUSDT"),
        ("mexc", "SOL_USDT"),
        ("kraken_futures", "PF_SOLUSD"),
        ("deribit_usdc", "SOL_USDC-PERPETUAL"),
        ("phemex", "SOLUSDT"),
    ]:
        state = {
            "positions": {
                "SOL": {
                    "coin": "SOL",
                    "cex_venue": venue,
                    "cex_raw_symbol": raw_sym,
                    "hl_sign": -1.0,
                    "entry_hl_mark_px": 150.0,
                    "entry_cex_mark_px": 149.9,
                    "last_hl_px": 151.0,
                    "last_cex_px": 150.9,
                }
            }
        }
        info = ps.resolve_position(state, "cex_dex_paper", "SOL")
        assert info is not None
        cex_leg = next(lg for lg in info["legs"] if lg["venue"] == venue)
        assert cex_leg["fetch_venue"] == venue
        assert cex_leg["fetch_symbol"] == raw_sym

    # Missing cex_raw_symbol keeps fetch_venue=None
    state_no_sym = {
        "positions": {
            "SOL": {"coin": "SOL", "cex_venue": "gate", "hl_sign": -1.0, "last_hl_px": 150.0, "last_cex_px": 150.0}
        }
    }
    info_no_sym = ps.resolve_position(state_no_sym, "cex_dex_paper", "SOL")
    assert info_no_sym is not None
    cex_leg_no_sym = next(lg for lg in info_no_sym["legs"] if lg["venue"] == "gate")
    assert cex_leg_no_sym["fetch_venue"] is None


def test_m4_cross_dex_candles_and_other_market_id_persistence(tmp_path: Path) -> None:
    assert "dydx" not in ps._NON_FETCHABLE_DEX_PREFIXES
    assert ps._hip3_leg_source("dydx:BTC-USD", "dydx") == ("dydx", "dydx", "BTC-USD")

    # Aster uses cex_symbol fallback (incl. kilo coins), dYdX uses "{symbol}-USD", Lighter uses other_market_id
    state_samples = {
        "positions": {
            "kPEPE": {"coin": "kPEPE", "other_dex": "aster", "hl_sign": -1.0, "last_hl_px": 0.01, "last_other_px": 0.01},
            "SOL": {"coin": "SOL", "other_dex": "dydx", "hl_sign": -1.0, "last_hl_px": 150.0, "last_other_px": 150.0},
            "BTC": {
                "coin": "BTC",
                "other_dex": "lighter",
                "other_market_id": "158",
                "hl_sign": -1.0,
                "last_hl_px": 95_000.0,
                "last_other_px": 95_000.0,
            },
            "ETH": {"coin": "ETH", "other_dex": "lighter", "hl_sign": -1.0, "last_hl_px": 3_000.0, "last_other_px": 3_000.0},
        }
    }
    aster_info = ps.resolve_position(state_samples, "cross_dex_paper", "kPEPE")
    assert aster_info is not None
    aster_leg = next(lg for lg in aster_info["legs"] if lg["venue"] == "aster")
    assert (aster_leg["fetch_venue"], aster_leg["fetch_symbol"]) == ("aster", "1000PEPEUSDT")

    dydx_info = ps.resolve_position(state_samples, "cross_dex_paper", "SOL")
    assert dydx_info is not None
    dydx_leg = next(lg for lg in dydx_info["legs"] if lg["venue"] == "dydx")
    assert (dydx_leg["fetch_venue"], dydx_leg["fetch_symbol"]) == ("dydx", "SOL-USD")

    lt_info = ps.resolve_position(state_samples, "cross_dex_paper", "BTC")
    assert lt_info is not None
    lt_leg = next(lg for lg in lt_info["legs"] if lg["venue"] == "lighter")
    assert (lt_leg["fetch_venue"], lt_leg["fetch_symbol"]) == ("lighter", "158")

    lt_missing = ps.resolve_position(state_samples, "cross_dex_paper", "ETH")
    assert lt_missing is not None
    lt_missing_leg = next(lg for lg in lt_missing["legs"] if lg["venue"] == "lighter")
    assert (lt_missing_leg["fetch_venue"], lt_missing_leg["fetch_symbol"]) == (None, None)

    # Verify hl_cross_dex_paper persists other_market_id & raw_other_symbol on OPEN and backfills on tick update
    t0 = 1_796_000_000_000
    cfg = xdp.CrossDexPaperConfig(
        min_persistence_ticks=1,
        min_streak_spacing_hours=0.0,
        min_tick_interval_ms=0,
        enable_basis_carry_combo=False,
        max_breakeven_hours=240.0,
        require_7d_hl_funding_stability=False,
        min_roe_excess_over_reserve_apr_pct=0.0,
    )
    hl_q = {"SOL": _q("hyperliquid", "SOL", "SOL", 100.0, 60.0)}
    lt_q = {"SOL": _q("lighter", "SOL", "42", 100.0, 0.0)}
    books = lambda _d, _s: ([(99.99, 10_000.0)], [(100.01, 10_000.0)])  # noqa: E731

    r_open = xdp.run_cross_dex_paper_tick(
        client=None,
        state_dir=tmp_path / "open_case",
        cfg=cfg,
        now_ms=t0,
        hl_quotes=hl_q,
        lighter_quotes=lt_q,
        extended_quotes={},
        book_fetcher=books,
    )
    pos_open = r_open["state"]["positions"]["SOL"]
    assert pos_open["raw_other_symbol"] == "42"
    assert pos_open["other_market_id"] == "42"

    # Legacy position lacking other_market_id / raw_other_symbol gets backfilled on next tick
    legacy_dir = tmp_path / "legacy_case"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    legacy_pos = {k: v for k, v in pos_open.items() if k not in {"raw_other_symbol", "other_market_id"}}
    legacy_state = dict(r_open["state"])
    legacy_state["positions"] = {"SOL": legacy_pos}
    legacy_state["last_tick_ms"] = t0
    (legacy_dir / "state.json").write_text(json.dumps(legacy_state), encoding="utf-8")

    r_upd = xdp.run_cross_dex_paper_tick(
        client=None,
        state_dir=legacy_dir,
        cfg=cfg,
        now_ms=t0 + HOUR_MS,
        hl_quotes=hl_q,
        lighter_quotes=lt_q,
        extended_quotes={},
        book_fetcher=books,
    )
    pos_upd = r_upd["state"]["positions"]["SOL"]
    assert pos_upd["raw_other_symbol"] == "42"
    assert pos_upd["other_market_id"] == "42"


def test_m4_autopilot_validates_reserve_symbols_and_returns_404_for_fake(tmp_path: Path) -> None:
    ap_state = {
        "cta_state": {"weights": {"BTC": 0.1}, "leg_opened_ms": {"BTC": 1_796_000_000_000}, "last_closes": {"BTC": 95000.0}},
        "sleeve_allocations_usd": {
            "tier0_lending_reserve": 50_000.0,
            "hyperevm_yield_stack": 25_000.0,
            "hlp_savings_reserve": 0.0,  # Inactive (zero allocation)
            "spot_perp_paper": 100_000.0,  # Strategy sleeve, not reserve
        },
    }
    ap_path = tmp_path / "hl_autopilot" / "state.json"
    ap_path.parent.mkdir(parents=True, exist_ok=True)
    ap_path.write_text(json.dumps(ap_state), encoding="utf-8")

    # Active reserves resolve to kind="reserve"
    for valid_sym in ("tier0_lending_reserve", "Tier-0 Lending (20.0%)", "hyperevm_yield_stack", "HyperEVM Yield Stack (10.0%)"):
        res = ps.resolve_position(ap_state, "autopilot", valid_sym)
        assert res is not None and res["kind"] == "reserve", valid_sym

    # Inactive reserve, strategy sleeve name, and arbitrary fake symbols return None -> HTTP 404
    client = TestClient(create_app(data_root=tmp_path, build_sha="deadbeef"))
    for bad_sym in ("hlp_savings_reserve", "HLP Savings (31.0%)", "hlp_vault", "spot_perp_paper", "FAKE_SYMBOL", "BTC"):
        assert ps.resolve_position(ap_state, "autopilot", bad_sym) is None, bad_sym
        resp = client.get("/api/v1/positions/spread-history", params={"strategy_id": "autopilot", "symbol": bad_sym})
        assert resp.status_code == 404, bad_sym

    # Active reserve succeeds via API
    ok_resp = client.get(
        "/api/v1/positions/spread-history",
        params={"strategy_id": "autopilot", "symbol": "Tier-0 Lending (20.0%)"},
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["kind"] == "reserve"


def test_m4_live_ticks_inverts_basis_bps_when_direction_flips() -> None:
    svc = ld.LiveDeskService(http_client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={}))))
    svc._record_spread_tick("BTC", "binance", True, 40.0, basis_bps=12.5, ts_ms=1000)
    svc._record_spread_tick("BTC", "binance", False, 30.0, basis_bps=8.25, ts_ms=2000)
    svc._record_spread_tick("BTC", "binance", False, 20.0, basis_bps=None, ts_ms=3000)

    ticks_short = svc._get_live_ticks("BTC", "binance", short_hl=True)
    assert ticks_short == [
        {"ts_ms": 1000, "spread_apr_pct": 40.0, "basis_bps": 12.5},
        {"ts_ms": 2000, "spread_apr_pct": -30.0, "basis_bps": -8.25},
        {"ts_ms": 3000, "spread_apr_pct": -20.0, "basis_bps": None},
    ]

    ticks_long = svc._get_live_ticks("BTC", "binance", short_hl=False)
    assert ticks_long == [
        {"ts_ms": 1000, "spread_apr_pct": -40.0, "basis_bps": -12.5},
        {"ts_ms": 2000, "spread_apr_pct": 30.0, "basis_bps": 8.25},
        {"ts_ms": 3000, "spread_apr_pct": 20.0, "basis_bps": None},
    ]


def test_m4_bitget_mexc_phemex_funding_history_pagination_covers_7d_1h_coins() -> None:
    end_ms = 1_796_500_000_000 // HOUR_MS * HOUR_MS
    start_ms = end_ms - 167 * HOUR_MS  # 168 hourly points (full 7d)
    all_ts_desc = [end_ms - i * HOUR_MS for i in range(168)]
    all_ts_asc = list(reversed(all_ts_desc))

    # 1. Bitget pagination (pageNo=1, 2)
    bg_pages: list[int] = []

    def bg_handler(req: httpx.Request) -> httpx.Response:
        pno = int(req.url.params["pageNo"])
        bg_pages.append(pno)
        chunk = all_ts_desc[(pno - 1) * 100 : pno * 100]
        return httpx.Response(200, json={"data": [{"fundingTime": str(t), "fundingRate": "0.0001"} for t in chunk]})

    with httpx.Client(transport=httpx.MockTransport(bg_handler)) as client:
        bg_ev = cxd._fetch_cex_settled_funding_events(client, "bitget", "SOLUSDT", start_ms, end_ms, now_ms=end_ms)
    assert bg_pages == [1, 2]
    assert bg_ev is not None and len(bg_ev) == 168 and bg_ev[0][0] == start_ms and bg_ev[-1][0] == end_ms

    # 2. MEXC pagination (page_num=1, 2)
    mx_pages: list[int] = []

    def mx_handler(req: httpx.Request) -> httpx.Response:
        pno = int(req.url.params["page_num"])
        mx_pages.append(pno)
        chunk = all_ts_desc[(pno - 1) * 100 : pno * 100]
        return httpx.Response(
            200, json={"data": {"resultList": [{"settleTime": t, "fundingRate": 0.0001} for t in chunk]}}
        )

    with httpx.Client(transport=httpx.MockTransport(mx_handler)) as client:
        mx_ev = cxd._fetch_cex_settled_funding_events(client, "mexc", "SOL_USDT", start_ms, end_ms, now_ms=end_ms)
    assert mx_pages == [1, 2]
    assert mx_ev is not None and len(mx_ev) == 168 and mx_ev[0][0] == start_ms and mx_ev[-1][0] == end_ms

    # 3a. Phemex pagination (ascending from start, official docs)
    ph_asc_calls = {"n": 0}

    def ph_asc_handler(req: httpx.Request) -> httpx.Response:
        ph_asc_calls["n"] += 1
        assert req.url.params["symbol"] == ".SOLUSDTFR8H"
        s_q = int(req.url.params["start"])
        e_q = int(req.url.params["end"])
        chunk = [t for t in all_ts_asc if s_q <= t <= e_q][:100]
        return httpx.Response(
            200, json={"data": {"rows": [{"fundingTime": t, "fundingRate": "0.0001"} for t in chunk]}}
        )

    with httpx.Client(transport=httpx.MockTransport(ph_asc_handler)) as client:
        ph_asc_ev = cxd._fetch_cex_settled_funding_events(client, "phemex", "SOLUSDT", start_ms, end_ms, now_ms=end_ms)
    assert ph_asc_calls["n"] == 2
    assert ph_asc_ev is not None and len(ph_asc_ev) == 168 and ph_asc_ev[0][0] == start_ms and ph_asc_ev[-1][0] == end_ms

    # 3b. Phemex pagination (descending from end)
    ph_desc_calls = {"n": 0}

    def ph_desc_handler(req: httpx.Request) -> httpx.Response:
        ph_desc_calls["n"] += 1
        s_q = int(req.url.params["start"])
        e_q = int(req.url.params["end"])
        chunk = [t for t in all_ts_desc if s_q <= t <= e_q][:100]
        return httpx.Response(
            200, json={"data": {"rows": [{"fundingTime": t, "fundingRate": "0.0001"} for t in chunk]}}
        )

    with httpx.Client(transport=httpx.MockTransport(ph_desc_handler)) as client:
        ph_desc_ev = cxd._fetch_cex_settled_funding_events(client, "phemex", "SOLUSDT", start_ms, end_ms, now_ms=end_ms)
    assert ph_desc_calls["n"] == 2
    assert ph_desc_ev is not None and len(ph_desc_ev) == 168 and ph_desc_ev[0][0] == start_ms and ph_desc_ev[-1][0] == end_ms


def test_m4_live_arb_history_basis_stats_requires_at_least_two_historical_points() -> None:
    assert arb_hist._basis_stats([]) == (None, None, None, None)
    assert arb_hist._basis_stats([12.5]) == (None, None, None, None)
    assert arb_hist._basis_stats([10.0, 20.0]) == (15.0, 5.0, 10.0, 20.0)

    now_ms = (1_796_750_000_000 // HOUR_MS) * HOUR_MS + 15 * 60_000
    h0 = (now_ms // HOUR_MS) * HOUR_MS
    hl_q = _q("hyperliquid", "HYPE", "HYPE", 25.00, 15.0)
    var_q = _q("variational", "HYPE", "HYPE", 25.05, 45.0)

    # 0 historical points + 1 live mark -> stats (mean/std/min/max) are None while basis_now_bps is preserved
    res_zero = arb_hist.build_live_arb_history_payload(
        coin="HYPE",
        venue_key="variational",
        leg_a_venue="hyperliquid",
        leg_a_label="HL",
        leg_a_quote=hl_q,
        leg_b_venue="variational",
        leg_b_label="Variational",
        leg_b_quote=var_q,
        short_a=False,
        now_ms=now_ms,
        fetch_closes=lambda _v, _s, _a, _b: {},
        fetch_funding=lambda _v, _s, _a, _b, _h: {},
    )
    assert len(res_zero["points"]) == 1
    assert res_zero["stats"]["basis_now_bps"] == pytest.approx(20.0, abs=0.05)
    assert res_zero["stats"]["basis_mean_bps"] is None
    assert res_zero["stats"]["basis_std_bps"] is None
    assert res_zero["stats"]["basis_min_bps"] is None
    assert res_zero["stats"]["basis_max_bps"] is None

    # 1 historical candle bar + 1 live mark -> still < 2 historical points -> stats remain None
    bybit_q = _q("bybit", "HYPE", "HYPEUSDT", 25.05, 45.0, interval_h=8.0)
    res_one = arb_hist.build_live_arb_history_payload(
        coin="HYPE",
        venue_key="bybit",
        leg_a_venue="hyperliquid",
        leg_a_label="HL",
        leg_a_quote=hl_q,
        leg_b_venue="bybit",
        leg_b_label="Bybit",
        leg_b_quote=bybit_q,
        short_a=False,
        now_ms=now_ms,
        fetch_closes=lambda v, _s, _a, _b: {h0 - HOUR_MS: 25.0} if v == "hyperliquid" else {h0 - HOUR_MS: 25.03},
        fetch_funding=lambda _v, _s, _a, _b, _h: {},
    )
    assert len(res_one["points"]) == 2
    assert res_one["stats"]["basis_now_bps"] == pytest.approx(20.0, abs=0.05)
    assert res_one["stats"]["basis_mean_bps"] is None
    assert res_one["stats"]["basis_std_bps"] is None
    assert res_one["stats"]["basis_min_bps"] is None
    assert res_one["stats"]["basis_max_bps"] is None


# --------------------------------------------------------------------------- C2: exit_only preserves spread_streaks


def test_c2_cross_dex_exit_only_preserves_spread_and_combo_streaks(tmp_path: Path) -> None:
    t0 = 1_796_100_000_000
    cfg = xdp.CrossDexPaperConfig(
        min_persistence_ticks=2,
        min_streak_spacing_hours=0.40,
        min_tick_interval_ms=1_200_000,
        enable_basis_carry_combo=True,
        combo_min_apr_pct=15.0,
        entry_apr_pct=25.0,
        max_breakeven_hours=240.0,
        require_7d_hl_funding_stability=False,
        min_roe_excess_over_reserve_apr_pct=0.0,
    )
    books = lambda _d, _s: ([(2.9997, 10_000.0)], [(3.0003, 10_000.0)])  # noqa: E731
    hl_good = {"NEAR": _q("hyperliquid", "NEAR", "NEAR", 3.0, 45.0)}
    ext_good = {"NEAR": _q("extended", "NEAR", "NEAR-USD", 3.0, 0.0)}

    # Tick 1 (full): builds streak n=1 for both spread_streaks and combo_streaks
    r1 = xdp.run_cross_dex_paper_tick(
        client=None,
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0,
        hl_quotes=hl_good,
        lighter_quotes={},
        extended_quotes=ext_good,
        book_fetcher=books,
    )
    assert r1["status"] == "ok"
    assert r1["state"]["positions"] == {}
    streaks_after_t0 = dict(r1["state"]["spread_streaks"])
    combo_after_t0 = dict(r1["state"]["combo_streaks"])
    assert len(streaks_after_t0) == 1
    assert len(combo_after_t0) == 1

    # Tick 2 (+15m, exit_only=True with low/non-qualifying spread): MUST NOT wipe spread_streaks or combo_streaks!
    hl_dip = {"NEAR": _q("hyperliquid", "NEAR", "NEAR", 3.0, 2.0)}
    r_risk = xdp.run_cross_dex_paper_tick(
        client=None,
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0 + 900_000,
        hl_quotes=hl_dip,
        lighter_quotes={},
        extended_quotes=ext_good,
        book_fetcher=books,
        exit_only=True,
    )
    assert r_risk["status"] == "ok"
    assert r_risk["state"]["spread_streaks"] == streaks_after_t0
    assert r_risk["state"]["combo_streaks"] == combo_after_t0

    # Tick 3 (+30m, full tick with qualifying spread): streak advances to 2 and opens NEAR
    r2 = xdp.run_cross_dex_paper_tick(
        client=None,
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0 + 1_800_000,
        hl_quotes=hl_good,
        lighter_quotes={},
        extended_quotes=ext_good,
        book_fetcher=books,
    )
    assert r2["status"] == "ok"
    assert "NEAR" in r2["state"]["positions"]


# --------------------------------------------------------------------------- L2: INTERVAL_MISMATCH on both legs


def test_l2_interval_mismatch_checks_both_legs_for_cross_venue_pairs() -> None:
    svc = ld.LiveDeskService(http_client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={}))))

    def _row(iv_a: float, iv_b: float, apr_a: float = 130.0, apr_b: float = 10.0) -> dict[str, Any]:
        qa = _q("binance", "BTC", "BTCUSDT", 95_000.0, apr_a, interval_h=iv_a)
        qb = _q("dydx", "BTC", "BTC-USD", 95_000.0, apr_b, interval_h=iv_b)
        return svc._build_arb_row(
            coin="BTC",
            q_a=qa,
            q_b=qb,
            leg_a_venue="binance",
            leg_a_label="Binance",
            leg_a_type="CEX",
            leg_b_venue="dydx",
            leg_b_label="dYdX v4",
            leg_b_type="DEX",
            venue_key="binance:dydx",
            venue_label="Binance ↔ dYdX v4",
            venue_type="CEX×DEX",
            rt_cost_bps=15.0,
        )

    # leg_a=8h, leg_b=1h -> MUST flag INTERVAL_MISMATCH (previously missed!)
    assert "INTERVAL_MISMATCH" in _row(8.0, 1.0)["risk_flags"]
    # leg_a=1h, leg_b=8h -> MUST flag INTERVAL_MISMATCH
    assert "INTERVAL_MISMATCH" in _row(1.0, 8.0)["risk_flags"]
    # leg_a=4h, leg_b=8h -> MUST flag INTERVAL_MISMATCH
    assert "INTERVAL_MISMATCH" in _row(4.0, 8.0)["risk_flags"]
    # leg_a=8h, leg_b=8h -> same interval, MUST NOT flag INTERVAL_MISMATCH (previously false positive!)
    assert "INTERVAL_MISMATCH" not in _row(8.0, 8.0)["risk_flags"]
    # leg_a=1h, leg_b=1h -> same interval, MUST NOT flag INTERVAL_MISMATCH
    assert "INTERVAL_MISMATCH" not in _row(1.0, 1.0)["risk_flags"]
