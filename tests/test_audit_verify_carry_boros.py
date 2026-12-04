"""Focused regression tests for Carry & Boros audit fixes."""

from __future__ import annotations

import inspect
from pathlib import Path

import httpx
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_boros_paper as bp
from hl_quant import hl_cex_dex_paper as cxdp
from hl_quant import hl_cross_dex_paper as cdp
from hl_quant import hl_spot_perp_arb as spa
from scripts.analytics import run_hl_boros_paper_tick as boros_cli
from scripts.analytics import run_hl_cex_dex_paper_tick as cex_dex_cli


def _q(dex: str, coin: str, raw: str, mark: float, apr: float, vol: float = 20_000_000.0) -> cds.DexMarketQuote:
    return cds.DexMarketQuote(
        dex=dex,
        coin=coin,
        raw_symbol=raw,
        mark_px=mark,
        funding_rate_h=apr / 100.0 / cds.HOURS_PER_YEAR,
        funding_apr_pct=apr,
        day_vol_usd=vol,
        oi_usd=50_000_000.0,
        spread_bps=1.0,
    )


def _book_with_basis(mid: float, basis_bps: float) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Return a deep L2 book shifted by basis_bps."""
    shifted = mid * (1.0 + basis_bps / 1e4)
    qty = max(1_000.0, 200_000.0 / max(shifted, 1e-6))
    return [(shifted * 0.99999, qty)], [(shifted * 1.00001, qty)]


def _flat_book(mid: float, spread_bps: float = 2.0, depth_usd: float = 200_000.0) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    half = mid * (spread_bps / 2.0) / 1e4
    sz = depth_usd / max(mid, 1e-6)
    return [(mid - half, sz)], [(mid + half, sz)]


# ---------------------------------------------------------------------------
# 1. hl_cex_dex_paper: APR-normalized total-payback basis gate & EWMA entry seed
# ---------------------------------------------------------------------------


def test_cex_dex_apr_normalized_basis_gate_allows_fast_payback_and_blocks_floor(tmp_path: Path):
    """exec_basis between max_adverse_exec_basis_bps (-80) and min_exec_basis_bps (-3)
    passes when total payback <= max_payback_hours, fails when > max_payback_hours or < -80 bps."""

    def make_book_fetcher(hl_shift_bps: float):
        def fetcher(dex: str, raw_symbol: str, coin: str | None = None):
            if dex == "hyperliquid":
                return _book_with_basis(100.0, hl_shift_bps)
            return _book_with_basis(100.0, 0.0)

        return fetcher

    t0 = 1_795_700_000_000
    base_cfg = dict(
        starting_capital_usd=100_000.0,
        slot_notional_usd=5_000.0,
        entry_apr_pct=15.0,
        min_persistence_ticks=1,
        require_7d_hl_funding_stability=False,
        enforce_cex_settlement_clock=False,
        use_passive_alo=False,
        entry_mode="taker",
        enable_maker_first_legging=False,
        enable_adaptive_book_mark_div=False,
        max_book_mark_divergence_bps=200.0,
        min_exec_basis_bps=-3.0,
        max_adverse_exec_basis_bps=-80.0,
        max_payback_hours=36.0,
        min_half_life_to_breakeven_ratio=0.0,
        min_roe_excess_over_reserve_apr_pct=0.0,
        credit_entry_basis_in_breakeven=False,
    )

    # Case A: exec_basis ~ -15 bps, ewma_apr = 150% -> (21 + 15) / (150 / 87.6) = 21.0h <= 36h -> OPEN
    cfg_a = cxdp.CexDexPaperConfig(**base_cfg)
    with httpx.Client() as client:
        res_a = cxdp.run_cex_dex_paper_tick(
            client,
            state_dir=tmp_path / "case_a",
            cfg=cfg_a,
            now_ms=t0,
            hl_quotes={"ETH": _q("hyperliquid", "ETH", "ETH", 100.0, 150.0)},
            cex_quotes_by_venue={"binance": {"ETH": _q("binance", "ETH", "ETHUSDT", 100.0, 0.0)}},
            book_fetcher=make_book_fetcher(-15.0),
        )
    assert "ETH" in res_a["state"]["positions"]
    assert "basis_gate" not in (res_a["state"].get("gate_rejections") or {})

    # Case B: exec_basis ~ -15 bps, ewma_apr = 20% -> (21 + 15) / (20 / 87.6) = 157.7h > 36h -> REJECTED (basis_gate)
    with httpx.Client() as client:
        res_b = cxdp.run_cex_dex_paper_tick(
            client,
            state_dir=tmp_path / "case_b",
            cfg=cfg_a,
            now_ms=t0,
            hl_quotes={"ETH": _q("hyperliquid", "ETH", "ETH", 100.0, 20.0)},
            cex_quotes_by_venue={"binance": {"ETH": _q("binance", "ETH", "ETHUSDT", 100.0, 0.0)}},
            book_fetcher=make_book_fetcher(-15.0),
        )
    assert res_b["state"]["positions"] == {}
    assert (res_b["state"].get("gate_rejections") or {}).get("basis_gate", 0) >= 1

    # Case C: exec_basis ~ -85 bps < max_adverse_exec_basis_bps (-80) -> REJECTED even with 500% APR
    with httpx.Client() as client:
        res_c = cxdp.run_cex_dex_paper_tick(
            client,
            state_dir=tmp_path / "case_c",
            cfg=cfg_a,
            now_ms=t0,
            hl_quotes={"ETH": _q("hyperliquid", "ETH", "ETH", 100.0, 500.0)},
            cex_quotes_by_venue={"binance": {"ETH": _q("binance", "ETH", "ETHUSDT", 100.0, 0.0)}},
            book_fetcher=make_book_fetcher(-85.0),
        )
    assert res_c["state"]["positions"] == {}
    assert (res_c["state"].get("gate_rejections") or {}).get("basis_gate", 0) >= 1

    # Case D: funding_mean_reversion_discount=0.35 with 230% APR and -70 bps exec_basis
    # Discounted carry = 149.5% -> (10 + 70) / (149.5 / 87.6) = 46.88h > 36h -> REJECTED (basis_gate)
    with httpx.Client() as client:
        res_d = cxdp.run_cex_dex_paper_tick(
            client,
            state_dir=tmp_path / "case_d",
            cfg=cxdp.CexDexPaperConfig(**{**base_cfg, "funding_mean_reversion_discount": 0.35, "hl_taker_fee_bps": 1.5, "cex_taker_fee_bps": 3.5}),
            now_ms=t0,
            hl_quotes={"ETH": _q("hyperliquid", "ETH", "ETH", 100.0, 230.0)},
            cex_quotes_by_venue={"binance": {"ETH": _q("binance", "ETH", "ETHUSDT", 100.0, 0.0)}},
            book_fetcher=make_book_fetcher(-70.0),
        )
    assert res_d["state"]["positions"] == {}
    assert (res_d["state"].get("gate_rejections") or {}).get("basis_gate", 0) >= 1


def test_cex_dex_stores_ewma_24h_apr_at_entry_and_seeds_ewma_spread(tmp_path: Path):
    """Position open stores ewma_24h_apr_at_entry and seeds ewma_spread_apr_pct with entry EWMA."""
    t0 = 1_795_700_000_000
    cfg = cxdp.CexDexPaperConfig(
        starting_capital_usd=100_000.0,
        slot_notional_usd=5_000.0,
        entry_apr_pct=15.0,
        min_persistence_ticks=2,
        ewma_alpha=0.5,
        require_7d_hl_funding_stability=False,
        enforce_cex_settlement_clock=False,
        use_passive_alo=False,
        entry_mode="taker",
        enable_maker_first_legging=False,
        max_payback_hours=100.0,
        min_half_life_to_breakeven_ratio=0.0,
        min_roe_excess_over_reserve_apr_pct=0.0,
    )

    def book_fn(dex: str, raw_symbol: str, coin: str | None = None):
        return _flat_book(100.0, spread_bps=1.0)

    with httpx.Client() as client:
        # Tick 1: spot = 20% -> EWMA = 20% (streak=1, not opened yet)
        cxdp.run_cex_dex_paper_tick(
            client,
            state_dir=tmp_path,
            cfg=cfg,
            now_ms=t0,
            hl_quotes={"ETH": _q("hyperliquid", "ETH", "ETH", 100.0, 20.0)},
            cex_quotes_by_venue={"binance": {"ETH": _q("binance", "ETH", "ETHUSDT", 100.0, 0.0)}},
            book_fetcher=book_fn,
        )
        # Tick 2: spot = 60% -> EWMA = 0.5*60 + 0.5*20 = 40% (streak=2, opened!)
        res2 = cxdp.run_cex_dex_paper_tick(
            client,
            state_dir=tmp_path,
            cfg=cfg,
            now_ms=t0 + 4 * 3_600_000,
            hl_quotes={"ETH": _q("hyperliquid", "ETH", "ETH", 100.0, 60.0)},
            cex_quotes_by_venue={"binance": {"ETH": _q("binance", "ETH", "ETHUSDT", 100.0, 0.0)}},
            book_fetcher=book_fn,
        )
    pos = res2["state"]["positions"]["ETH"]
    assert pos["entry_spread_apr_pct"] == pytest.approx(60.0)
    assert pos["ewma_24h_apr_at_entry"] == pytest.approx(40.0)
    assert pos["ewma_spread_apr_pct"] == pytest.approx(40.0)


def test_cex_dex_cli_exposes_max_adverse_exec_basis_bps():
    sig = inspect.signature(cex_dex_cli.main)
    assert "max_adverse_exec_basis_bps" in sig.parameters
    assert sig.parameters["max_adverse_exec_basis_bps"].default.default == -80.0


# ---------------------------------------------------------------------------
# 2. hl_cross_dex_paper: ewma_24h_apr_at_entry & ewma_spread_apr_pct seed
# ---------------------------------------------------------------------------


def test_cross_dex_stores_ewma_24h_apr_at_entry_and_seeds_ewma_spread(tmp_path: Path):
    t0 = 1_795_700_000_000
    cfg = cdp.CrossDexPaperConfig(
        starting_capital_usd=50_000.0,
        slot_notional_usd=5_000.0,
        entry_apr_pct=15.0,
        min_persistence_ticks=2,
        ewma_alpha=0.5,
        min_half_life_to_breakeven_ratio=0.0,
    )

    def fake_book(dex: str, sym: str):
        return _flat_book(2000.0, spread_bps=1.0)

    with httpx.Client() as client:
        # Tick 1: spread = 20% -> EWMA = 20%
        cdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path,
            cfg=cfg,
            now_ms=t0,
            hl_quotes={"ETH": _q("hyperliquid", "ETH", "ETH", 2000.0, 20.0)},
            lighter_quotes={"ETH": _q("lighter", "ETH", "ETH", 2000.0, 0.0)},
            book_fetcher=fake_book,
        )
        # Tick 2: spread = 60% -> EWMA = 40%
        res2 = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path,
            cfg=cfg,
            now_ms=t0 + 4 * 3_600_000,
            hl_quotes={"ETH": _q("hyperliquid", "ETH", "ETH", 2000.0, 60.0)},
            lighter_quotes={"ETH": _q("lighter", "ETH", "ETH", 2000.0, 0.0)},
            book_fetcher=fake_book,
        )
    pos = res2["state"]["positions"]["ETH"]
    assert pos["entry_spread_apr_pct"] == pytest.approx(60.0)
    assert pos["ewma_24h_apr_at_entry"] == pytest.approx(40.0)
    assert pos["ewma_spread_apr_pct"] == pytest.approx(40.0)


# ---------------------------------------------------------------------------
# 3. hl_spot_perp_arb: sunk-cost switching payback guard on hlp_opportunity_cost
# ---------------------------------------------------------------------------


def test_spot_perp_hlp_opportunity_cost_respects_switching_payback_guard(tmp_path: Path):
    """Do not close for hlp_opportunity_cost unless exit_cost_bps / ((hlp_apr - current_roe) / 87.6) <= 72h."""
    assert spa.SpotPerpPaperConfig().max_reserve_switch_payback_hours == pytest.approx(72.0)

    t0 = 1_795_700_000_000

    def run_hlp_exit_scenario(sub_dir: Path, *, perp_apr: float, hlp_apr: float) -> dict:
        cfg = spa.SpotPerpPaperConfig(
            starting_capital_usd=100_000.0,
            slot_equity_usd=15_000.0,
            entry_apr_pct=15.0,
            exit_apr_pct=-5.0,
            ewma_exit_apr_pct=-20.0,
            min_clean_streak=1,
            exit_confirm_ticks=1,
            min_hold_hours_before_soft_exit=16.0,
            require_hlp_hurdle=True,
            hlp_hurdle_mult=1.0,
            max_hlp_reserve_share=0.50,
            max_reserve_switch_payback_hours=72.0,
            require_capital_adjusted_hurdle=False,
            enable_passive_underwater_roe_exit=False,
            enable_two_tier_exit_hysteresis=False,
            enable_boros_fixed_lock=False,
            use_alo_maker_execution=False,
            use_maker_fees=True,  # one_way_fee_bps = 5.5 bps
            enforce_half_life_gate=False,
            enforce_pre_settlement_ewma_filter=False,
            require_7d_funding_stability=False,
        )
        # Mock spot+perp markets + HLP APR via fetcher/quotes? Easiest: run tick 1 to open, mark payback_achieved, then tick 2.
        # Use MockTransport for Hyperliquid info endpoint.
        cur_funding_h = {"v": 50.0 / 100.0 / 8760.0}
        cur_hlp_apr = {"v": hlp_apr / 100.0}

        def handler(req: httpx.Request) -> httpx.Response:
            body = req.read().decode("utf-8")
            if "vaultDetails" in body:
                return httpx.Response(200, json={"apr": cur_hlp_apr["v"], "followers": [], "maxDistributable": 1_000_000.0})
            if "metaAndAssetCtxs" in body and "spotMeta" not in body:
                return httpx.Response(
                    200,
                    json=[
                        {"universe": [{"name": "HYPE", "maxLeverage": 10, "onlyIsolated": False}]},
                        [{"markPx": "20.0", "oraclePx": "20.0", "funding": str(cur_funding_h["v"]), "dayNtlVlm": "500000000", "openInterest": "1000000"}],
                    ],
                )
            if "spotMetaAndAssetCtxs" in body:
                return httpx.Response(
                    200,
                    json=[
                        {"tokens": [{"index": 0, "name": "USDC"}, {"index": 1, "name": "HYPE"}], "universe": [{"name": "@107", "tokens": [1, 0]}]},
                        [{"coin": "@107", "midPx": "20.0", "dayNtlVlm": "100000000"}],
                    ],
                )
            if "l2Book" in body:
                return httpx.Response(200, json={"levels": [[{"px": "19.998", "sz": "50000"}], [{"px": "20.002", "sz": "50000"}]]})
            if "spotClearinghouseState" in body:
                return httpx.Response(200, json={"balances": []})
            return httpx.Response(200, json={})

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            res1 = spa.run_spot_perp_paper_tick(client, state_dir=sub_dir, cfg=cfg, now_ms=t0)
            assert "HYPE" in res1["state"]["positions"]
            # Mark payback_achieved so the hlp_opportunity_cost branch can evaluate at t0 + 30h
            st_path = sub_dir / "state.json"
            import json

            st = json.loads(st_path.read_text())
            st["positions"]["HYPE"]["payback_achieved"] = True
            st["positions"]["HYPE"]["cum_funding_usd"] = 500.0
            st_path.write_text(json.dumps(st))

            cur_funding_h["v"] = perp_apr / 100.0 / 8760.0
            res2 = spa.run_spot_perp_paper_tick(client, state_dir=sub_dir, cfg=cfg, now_ms=t0 + 30 * 3_600_000)
        return res2

    # Case 1: hlp_apr=9.5%, live_opp_net_apr ~= 5.25% (< 9.5%*0.65=6.18%) -> uplift=4.25%, capital-normalized exit_cost ~ 4.125 bps -> 4.125/(4.25/87.6) = 85.0h > 72h -> HOLD
    res_hold = run_hlp_exit_scenario(tmp_path / "hold", perp_apr=7.0, hlp_apr=9.5)
    assert "HYPE" in res_hold["state"]["positions"]

    # Case 2: hlp_apr=25%, live_opp_net_apr ~= 5.0 * (10/12.67) ~= 3.95% -> uplift=21.05%, exit_cost ~ 6.5 bps -> 6.5/(21.05/87.6) = 27.0h <= 72h -> EXIT
    res_exit = run_hlp_exit_scenario(tmp_path / "exit", perp_apr=5.0, hlp_apr=25.0)
    assert "HYPE" not in res_exit["state"]["positions"]
    assert any("hlp_opportunity_cost" in str(t.get("reason", "")) for t in res_exit["trades_this_tick"])

    # Case 3: target_reserve_apr <= current_roe -> NEVER exit for hlp_opportunity_cost
    res_never = run_hlp_exit_scenario(tmp_path / "never", perp_apr=10.0, hlp_apr=6.0)
    assert "HYPE" in res_never["state"]["positions"]


# ---------------------------------------------------------------------------
# 4. hl_boros_paper & CLI: use_maker_entry_order 0.0 bps opening fee
# ---------------------------------------------------------------------------


def test_boros_maker_entry_order_models_zero_opening_fee_and_retains_ttm_exit():
    assert bp.BorosPaperConfig().use_maker_entry_order is False

    # Standalone Boros YU with TTM-scaled exit & maker entry
    cfg_maker = bp.BorosPaperConfig(
        boros_fee_bps=10.0,
        scale_boros_fee_by_ttm=True,
        include_perp_hedge_cost=False,
        use_maker_entry_order=True,
        use_limit_exit_order=True,
    )
    rt_m, entry_m, exit_m, perp_m, boros_m = bp._effective_boros_cost_bps(36.5, cfg_maker)
    assert entry_m == pytest.approx(0.0)
    assert perp_m == pytest.approx(0.0)
    # TTM scale = 36.5/365 = 0.1; exit_boros = 0.25 * (10 * 0.1) = 0.25 + 0.25 book = 0.50 bps
    assert exit_m == pytest.approx(0.50)
    assert rt_m == pytest.approx(0.50)
    assert boros_m == pytest.approx(0.50)

    # Compare against taker entry (default use_maker_entry_order=False)
    cfg_taker = bp.BorosPaperConfig(
        boros_fee_bps=10.0,
        scale_boros_fee_by_ttm=True,
        include_perp_hedge_cost=False,
        use_maker_entry_order=False,
        use_limit_exit_order=True,
    )
    rt_t, entry_t, exit_t, _, _ = bp._effective_boros_cost_bps(36.5, cfg_taker)
    assert entry_t == pytest.approx(1.0)  # 0.5 * 1.0 + 0.5 book
    assert exit_t == pytest.approx(exit_m)
    assert rt_t > rt_m

    # With perp hedge included & flat Boros fee: opening fee has 0.0 Boros component
    cfg_perp_maker = bp.BorosPaperConfig(
        boros_fee_bps=10.0,
        perp_round_trip_cost_bps=6.0,
        scale_boros_fee_by_ttm=False,
        include_perp_hedge_cost=True,
        use_maker_entry_order=True,
        use_limit_exit_order=False,
    )
    rt_pm, entry_pm, exit_pm, perp_pm, boros_pm = bp._effective_boros_cost_bps(30.0, cfg_perp_maker)
    assert entry_pm == pytest.approx(3.0)  # 0.5 * 6.0 perp + 0.0 Boros
    assert exit_pm == pytest.approx(8.0)   # 0.5 * 6.0 perp + 0.5 * 10.0 Boros
    assert rt_pm == pytest.approx(11.0)
    assert perp_pm == pytest.approx(6.0)
    assert boros_pm == pytest.approx(5.0)


def test_boros_cli_exposes_use_maker_entry_order_default_true():
    sig = inspect.signature(boros_cli.main)
    assert "use_maker_entry_order" in sig.parameters
    opt = sig.parameters["use_maker_entry_order"].default
    assert opt.default is True
    assert "--use-maker-entry-order/--no-use-maker-entry-order" in opt.param_decls
