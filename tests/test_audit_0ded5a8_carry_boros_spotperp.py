"""Comprehensive regression tests for Audit 0ded5a8 remediation across:
1. Pendle Boros YU (72h/7d EWMA, 12h exit hysteresis, strict TTM payback <= 0.4*TTM,
   Locked ROE >= Tier0 + 3%, gate diagnostics, Tier-0 idle cash sweep).
2. Spot+Perp exact 24h EWMA Locked Capital ROE hurdle, passive Maker ALO underwater-ROE exit,
   and P1 #7 Composite kHYPE / HyperLend collateral loop.
3. CEXxDEX, Cross-DEX, and HIP-3: $1,750-$2,000 TWAP child clip + Maker ALO first leg
   (with <=25% single-CEX cap and subslot LVR), 24h min-hold & 24h EWMA exit hysteresis,
   HIP-3 invariants, and universal DRY Tier-0 idle cash sweep across all 4 sleeves.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_analytics_risk as risk
from hl_quant import hl_boros_fixed_funding as boros
from hl_quant import hl_boros_paper as bp
from hl_quant import hl_cex_dex_paper as cxd
from hl_quant import hl_cross_dex_paper as cdx
from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import hl_hip3_paper as h3p
from hl_quant import hl_payback as pb
from hl_quant import hl_spot_perp_arb as spa
from hl_quant import hl_telemetry_diagnostics as td


def _ts_h(h: int) -> int:
    # Monday 2026-12-07 15:00 UTC (NY_REGULAR session) + h hours
    return int(datetime(2026, 12, 7, 15, 0, tzinfo=timezone.utc).timestamp() * 1000) + h * 3_600_000


def _write_live_tier0(data_root: Path, *, tier0_apr_pct: float = 11.24, hlp_apr_pct: float = 11.90) -> None:
    (data_root / "hl_hyperevm_defi").mkdir(parents=True, exist_ok=True)
    (data_root / "hl_hyperevm_defi" / "snapshot.json").write_text(
        json.dumps({"tier0_lending_apr_pct": tier0_apr_pct, "hlp_apr_pct": hlp_apr_pct}),
        encoding="utf-8",
    )
    (data_root / "hl_onchain_events").mkdir(parents=True, exist_ok=True)
    (data_root / "hl_onchain_events" / "latest_snapshot.json").write_text(
        json.dumps({"hlp_apr_pct": hlp_apr_pct}),
        encoding="utf-8",
    )


def _q(dex: str, coin: str, px: float, apr: float, *, raw_sym: str | None = None, oi: float = 10_000_000.0) -> cds.DexMarketQuote:
    return cds.DexMarketQuote(
        dex=dex,
        coin=coin,
        raw_symbol=raw_sym or coin,
        mark_px=px,
        oracle_px=px,
        funding_rate_h=apr / (cds.HOURS_PER_YEAR * 100.0),
        funding_apr_pct=apr,
        day_vol_usd=25_000_000.0,
        oi_usd=oi,
        spread_bps=1.0,
        funding_interval_h=1.0 if dex in ("hyperliquid", "lighter", "extended") else 8.0,
    )


# ---------------------------------------------------------------------------
# 1. Pendle Boros YU: 72h EWMA, 12h Hysteresis, TTM Payback <= 0.4*TTM, Locked ROE, Gates
# ---------------------------------------------------------------------------


def test_boros_72h_ewma_blocks_1h_dip_short_yu_and_spread_markets_use_ewma(tmp_path: Path) -> None:
    """1h HL dip to 3% while 72h EWMA is 10.95% must NOT open doomed short_yu at 7.43%."""
    _write_live_tier0(tmp_path, tier0_apr_pct=11.24)
    # Pure EWMA helper sanity: 71h at 10.95% + 1h dip to 3.0% stays ~10.84% (never 3.0%!)
    ew72 = boros.compute_funding_ewma_apr_pct([10.95] * 71 + [3.0], tau_hours=72.0, step_hours=1.0)
    assert ew72 is not None and 10.7 <= ew72 <= 10.95

    # parse_boros_market attaches 72h/7d EWMA for both solo HL and HL-GATE spread markets
    hl_q = {"BTC": _q("hyperliquid", "BTC", 95_000.0, 3.0)}
    gate_q = {"BTC": 1.0}
    raw_spread = {
        "marketId": 88,
        "tokenId": 3,
        "imData": {"name": "Hyperliquid BTC - Gate BTCUSDT", "symbol": "HYPERLIQUID-BTC-GATE-BTCUSDT-25DEC2026", "maturity": 1_900_000_000},
        "metadata": {"underlyingSymbol": "BTC", "isSpreadMarket": True},
        "data": {
            "timeToMaturity": int(22.3 * 86_400),
            "markApr": 0.0743,
            "midApr": 0.0743,
            "floatingApr": 0.02,
            "bestBid": 0.0743,
            "bestAsk": 0.0790,
            "notionalOI": 500_000.0,
            "volume24h": 150_000.0,
        },
    }
    parsed = boros.parse_boros_market(
        raw_spread,
        hl_quotes=hl_q,
        gate_quotes=gate_q,
        hl_ewma_72h_quotes={"BTC": 10.95},
        gate_ewma_72h_quotes={"BTC": 5.0},
    )
    assert parsed is not None
    assert parsed.ewma_72h_floating_apr_pct == pytest.approx(5.95)
    assert parsed.hl_ewma_72h_floating_apr_pct == pytest.approx(10.95)
    assert parsed.gate_ewma_72h_floating_apr_pct == pytest.approx(5.0)

    # Paper tick with 1h HL spot dip to 3.0% while 72h EWMA is 10.95% and bid=7.43%:
    # 1h edge would look like +4.43%, but 72h EWMA edge is 7.43 - 10.95 = -3.52% -> REJECTED!
    t0 = _ts_h(0)
    snap_dip = {
        "observed_at_ms": t0,
        "markets": [
            {
                "market_id": "hl-btc-dec26",
                "name": "Hyperliquid BTC 25 Dec 2026",
                "symbol": "HYPERLIQUID-BTC-25DEC2026",
                "underlying": "BTC",
                "is_spread_market": False,
                "is_hyperliquid": True,
                "is_actionable": True,
                "days_to_maturity": 30.0,
                "floating_apr_pct": 3.0,
                "ewma_72h_floating_apr_pct": 10.95,
                "best_bid_apr_pct": 7.43,
                "best_ask_apr_pct": 11.50,
                "mark_apr_pct": 7.43,
                "collateral_symbol": "USDT0",
            }
        ],
    }
    cfg = bp.BorosPaperConfig(
        hold_to_maturity=False,
        use_term_ewma_exit_reference=True,
        floating_ewma_tau_hours=72.0,
        exit_edge_apr_pct=-2.0,
        exit_inversion_hysteresis_hours=12.0,
        max_payback_ttm_share=0.40,
        min_locked_roe_excess_over_tier0_pct=3.0,
        min_spread_apr_pct=2.0,
        min_entry_edge_apr_pct=2.0,
    )
    res = bp.run_boros_paper_tick(state_dir=tmp_path / "hl_boros_paper", cfg=cfg, now_ms=t0, snapshot=snap_dip, data_root=tmp_path)
    assert res["tick"]["opened_count"] == 0
    assert res["state"]["positions"] == {}
    assert res["state"]["boros_gate_rejections_detail"].get("ewma_edge_below_hurdle", 0) >= 1


def test_boros_12h_exit_inversion_hysteresis_and_reset_on_recovery(tmp_path: Path) -> None:
    """edge_inverted exit requires ewma_72h_edge < -2.0% for >= 12.0 consecutive hours and resets on recovery."""
    _write_live_tier0(tmp_path, tier0_apr_pct=11.24)
    b_dir = tmp_path / "hl_boros_paper"
    t0 = _ts_h(0)
    cfg = bp.BorosPaperConfig(
        hold_to_maturity=False,
        use_term_ewma_exit_reference=True,
        floating_ewma_tau_hours=72.0,
        exit_edge_apr_pct=-2.0,
        exit_confirm_ticks=1,
        exit_inversion_hysteresis_hours=12.0,
        min_hold_hours_before_exit=0.0,
        min_cum_neg_bleed_bps_for_exit=0.0,
        require_exit_beats_cost=True,
        use_limit_exit_order=True,
        min_spread_apr_pct=4.0,
        max_payback_ttm_share=0.40,
        min_locked_roe_excess_over_tier0_pct=3.0,
    )

    def _mk_snap(ts: int, *, spot_flt: float, ewma72: float, dtm: float = 35.0) -> dict[str, Any]:
        return {
            "observed_at_ms": ts,
            "markets": [
                {
                    "market_id": "hl-eth-dec26",
                    "name": "Hyperliquid ETH 25 Dec 2026",
                    "symbol": "HYPERLIQUID-ETH-25DEC2026",
                    "underlying": "ETH",
                    "is_spread_market": False,
                    "is_hyperliquid": True,
                    "is_actionable": True,
                    "days_to_maturity": dtm,
                    "floating_apr_pct": spot_flt,
                    "ewma_72h_floating_apr_pct": ewma72,
                    "best_bid_apr_pct": 18.0,
                    "best_ask_apr_pct": 18.5,
                    "mark_apr_pct": 18.0,
                    "collateral_symbol": "USDT0",
                }
            ],
        }

    # Open short_yu at 18.0% fixed vs 10.0% 72h EWMA -> +8.0% edge (32% Gross Locked ROE > 14.24%)
    r0 = bp.run_boros_paper_tick(state_dir=b_dir, cfg=cfg, now_ms=t0, snapshot=_mk_snap(t0, spot_flt=10.0, ewma72=10.0), data_root=tmp_path)
    assert "hl-eth-dec26" in r0["state"]["positions"]

    # Single 1h spot spike to 25% while 72h EWMA is still 10.5% (+7.5% edge) -> MUST NOT invert or exit!
    r_1h = bp.run_boros_paper_tick(state_dir=b_dir, cfg=cfg, now_ms=t0 + 3_600_000, snapshot=_mk_snap(t0 + 3_600_000, spot_flt=25.0, ewma72=10.5), data_root=tmp_path)
    assert "hl-eth-dec26" in r_1h["state"]["positions"]
    assert r_1h["state"]["positions"]["hl-eth-dec26"]["edge_inverted_since_ms"] is None

    # Begin EWMA inversion (ewma72=21.5% -> edge = 18.0 - 21.5 = -3.5% < -2.0%) for 8 hours (< 12h) -> stays open!
    for h in (2, 6, 10):
        rh = bp.run_boros_paper_tick(state_dir=b_dir, cfg=cfg, now_ms=t0 + h * 3_600_000, snapshot=_mk_snap(t0 + h * 3_600_000, spot_flt=22.0, ewma72=21.5), data_root=tmp_path)
        assert "hl-eth-dec26" in rh["state"]["positions"]
    assert rh["state"]["positions"]["hl-eth-dec26"]["edge_inverted_hours"] == pytest.approx(8.0)

    # Recovery to ewma72=19.5% (edge = -1.5% >= -2.0%) -> resets hysteresis timer cleanly!
    r_rec = bp.run_boros_paper_tick(state_dir=b_dir, cfg=cfg, now_ms=t0 + 11 * 3_600_000, snapshot=_mk_snap(t0 + 11 * 3_600_000, spot_flt=19.5, ewma72=19.5), data_root=tmp_path)
    assert "hl-eth-dec26" in r_rec["state"]["positions"]
    assert r_rec["state"]["positions"]["hl-eth-dec26"]["edge_inverted_since_ms"] is None
    assert r_rec["state"]["positions"]["hl-eth-dec26"]["edge_inverted_hours"] == 0.0

    # Re-invert at h=12..23 (11h elapsed -> still < 12h, stays open), then at h=24 (12.0h elapsed -> exits!)
    for h in (12, 16, 20, 23):
        r_pre = bp.run_boros_paper_tick(state_dir=b_dir, cfg=cfg, now_ms=t0 + h * 3_600_000, snapshot=_mk_snap(t0 + h * 3_600_000, spot_flt=23.0, ewma72=22.0), data_root=tmp_path)
        assert "hl-eth-dec26" in r_pre["state"]["positions"]
    r_exit = bp.run_boros_paper_tick(state_dir=b_dir, cfg=cfg, now_ms=t0 + 24 * 3_600_000, snapshot=_mk_snap(t0 + 24 * 3_600_000, spot_flt=23.0, ewma72=22.0), data_root=tmp_path)
    assert "hl-eth-dec26" not in r_exit["state"]["positions"]
    assert r_exit["trades"][-1]["reason"].startswith("edge_inverted(")


def test_boros_strict_ttm_payback_locked_roe_and_real_gate_diagnostics(tmp_path: Path) -> None:
    """Blocks 660h payback on 535h TTM BTC-GATE and ROE < Tier0+3%, and populates /diagnostics/gates."""
    _write_live_tier0(tmp_path, tier0_apr_pct=11.24)
    b_dir = tmp_path / "hl_boros_paper"
    t0 = _ts_h(0)
    snap = {
        "observed_at_ms": t0,
        "markets": [
            # 1) Live 0ded5a8 trap: BTC-GATE 2.52% APR, 22.3d (535.2h) TTM -> payback = 660.5h > 0.4*535.2h (214h)!
            {
                "market_id": "btc-gate-trap",
                "name": "Hyperliquid BTC - Gate BTCUSDT",
                "symbol": "HYPERLIQUID-BTC-GATE-BTCUSDT-25DEC2026",
                "underlying": "BTC",
                "is_spread_market": True,
                "is_hyperliquid": True,
                "is_actionable": True,
                "days_to_maturity": 22.3,
                "floating_apr_pct": 0.0,
                "spread_floating_apr_pct": 0.0,
                "hl_ewma_72h_floating_apr_pct": 4.0,
                "gate_ewma_72h_floating_apr_pct": 4.0,
                "best_bid_apr_pct": 2.52,
                "best_ask_apr_pct": 3.00,
                "mark_apr_pct": 2.52,
                "collateral_symbol": "USDT0",
            },
            # 2) Passes TTM payback (60d=1440h TTM, 3.0% edge -> payback=554.8h <= 576h),
            #    but Gross Locked ROE = 3.0 / 0.25 = 12.0% < 11.24 + 3.0 = 14.24% -> rejected!
            {
                "market_id": "low-roe-trap",
                "name": "Hyperliquid SOL 60d",
                "symbol": "HYPERLIQUID-SOL-60D",
                "underlying": "SOL",
                "is_spread_market": False,
                "is_hyperliquid": True,
                "is_actionable": True,
                "days_to_maturity": 60.0,
                "floating_apr_pct": 10.0,
                "ewma_72h_floating_apr_pct": 10.0,
                "best_bid_apr_pct": 13.0,
                "best_ask_apr_pct": 13.5,
                "mark_apr_pct": 13.0,
                "collateral_symbol": "USDT0",
            },
            # 3) Genuine high-ROE lock: 20% fixed vs 10% EWMA (+10% edge, 40% Locked ROE >= 14.24%, payback=166h <= 288h)
            {
                "market_id": "good-lock",
                "name": "Hyperliquid HYPE 30d",
                "symbol": "HYPERLIQUID-HYPE-30D",
                "underlying": "HYPE",
                "is_spread_market": False,
                "is_hyperliquid": True,
                "is_actionable": True,
                "days_to_maturity": 30.0,
                "floating_apr_pct": 10.0,
                "ewma_72h_floating_apr_pct": 10.0,
                "best_bid_apr_pct": 20.0,
                "best_ask_apr_pct": 20.5,
                "mark_apr_pct": 20.0,
                "collateral_symbol": "USDT0",
            },
        ],
    }
    cfg = bp.BorosPaperConfig(
        use_term_ewma_exit_reference=True,
        max_payback_ttm_share=0.40,
        max_breakeven_ttm_ratio=0.40,
        min_locked_roe_excess_over_tier0_pct=3.0,
        min_spread_apr_pct=2.0,
    )
    res = bp.run_boros_paper_tick(state_dir=b_dir, cfg=cfg, now_ms=t0, snapshot=snap, data_root=tmp_path)
    st = res["state"]
    assert list(st["positions"].keys()) == ["good-lock"]
    assert st["boros_gate_rejections_detail"]["ttm_payback_exceeds_maturity"] == 1
    assert st["boros_gate_rejections_detail"]["locked_roe_below_tier0_hurdle"] == 1
    assert st["signals_passed_count"] == 1
    assert st["total_evaluated"] == 3

    # Verify /diagnostics/gates reads Boros rejections accurately (NOT 100% pass rate!)
    gates_payload = td.build_gates_diagnostics_payload(tmp_path)
    boros_diag = gates_payload["by_strategy"]["boros_paper"]
    assert boros_diag["total_evaluated"] == 3
    assert boros_diag["passed"] == 1
    assert boros_diag["rejected"] == 2
    assert boros_diag["pass_rate_pct"] == pytest.approx(33.33, abs=0.1)
    assert boros_diag["counts_by_reason"]["payback_gate"] == 1
    assert boros_diag["counts_by_reason"]["roe_hurdle"] == 1


# ---------------------------------------------------------------------------
# 2. Spot+Perp: Locked Capital ROE Entry Hurdle, Passive Underwater Exit, kHYPE/HyperLend Loop
# ---------------------------------------------------------------------------


def test_spot_perp_exact_24h_ewma_locked_roe_hurdle_and_blocks_10_95_sol_zec(tmp_path: Path) -> None:
    """Exact Locked Capital ROE formula blocks 10.95% SOL/ZEC & 1h spikes; eliminates entry/exit asymmetry."""
    # Exact formula check: (max(11.24, 11.90) + 0.06 * 365 / 7 + 2.0) * (1 + 1/2.3) = 17.0286 * 1.4348 = 24.43%
    req_roe_alo, req_nom_alo = spa.compute_spot_perp_locked_roe_hurdle_apr(
        tier0_apr_pct=11.24,
        hlp_apr_pct=11.90,
        rt_cost_bps=6.0,
        capital_lock_multiplier=1.0 + 1.0 / 2.3,
        amort_days=7.0,
        buffer_apr_pct=2.0,
    )
    assert req_roe_alo == pytest.approx(17.0286, abs=0.01)
    assert req_nom_alo == pytest.approx(24.4323, abs=0.02)

    req_roe_tk, req_nom_tk = spa.compute_spot_perp_locked_roe_hurdle_apr(
        tier0_apr_pct=10.42,
        hlp_apr_pct=11.00,
        rt_cost_bps=14.0,
        capital_lock_multiplier=1.0 + 1.0 / 2.3,
        amort_days=7.0,
        buffer_apr_pct=2.0,
    )
    assert req_roe_tk == pytest.approx(20.30, abs=0.01)
    assert req_nom_tk == pytest.approx(29.1261, abs=0.02)

    _write_live_tier0(tmp_path, tier0_apr_pct=11.24, hlp_apr_pct=11.90)
    sp_dir = tmp_path / "hl_spot_perp_paper"
    t0 = _ts_h(0)

    def _mk(coin: str, spot_pair: str, funding_apr: float, *, hist_aprs: list[float] | None = None) -> dict[str, Any]:
        row: dict[str, Any] = {
            "base_symbol": coin,
            "spot_pair": spot_pair,
            "spot_token": coin,
            "quote_token": "USDC",
            "is_proxy_hedge": False,
            "only_isolated": False,
            "max_leverage": 20,
            "spot_mid_px": 100.0,
            "perp_mark_px": 100.12,  # +12 bps favorable basis (must NOT bypass strict Locked ROE hurdle!)
            "perp_oracle_px": 100.0,
            "funding_rate_h": funding_apr / (spa.HOURS_PER_YEAR * 100.0),
            "spot_day_vol_usd": 15_000_000.0,
            "perp_day_vol_usd": 80_000_000.0,
            "perp_oi_usd": 40_000_000.0,
        }
        if hist_aprs is not None:
            row["funding_history"] = [a / (spa.HOURS_PER_YEAR * 100.0) for a in hist_aprs]
        return row

    books = lambda _k: ([(99.995, 5_000.0)], [(100.005, 5_000.0)])
    cfg = spa.SpotPerpPaperConfig(
        min_clean_streak=1,
        enforce_settlement_window=False,
        enforce_half_life_gate=False,
        enforce_pre_settlement_ewma_filter=False,
        require_7d_funding_stability=False,
        require_hlp_hurdle=True,
        require_capital_adjusted_hurdle=True,
        include_hlp_in_capital_hurdle=True,
        use_24h_ewma_roe_hurdle=True,
        hurdle_amortization_days=7.0,
        locked_roe_buffer_apr_pct=2.0,
        positive_basis_fast_track_cover_ratio=0.80,  # must be ignored when use_24h_ewma_roe_hurdle=True!
        target_perp_leverage=2.3,
        liquid_pair_perp_leverage=2.3,
        enable_khype_collateral_loop=False,
    )
    mkts = [
        _mk("SOL", "@156", 10.95, hist_aprs=[10.95] * 24),  # 10.95% -> 7.6% ROE -> MUST REJECT
        _mk("ZEC", "@200", 40.0, hist_aprs=[10.95] * 23 + [40.0]),  # 1h spike to 40%, 24h EWMA ~12.1% -> MUST REJECT
        _mk("ETH", "@151", 32.0, hist_aprs=[32.0] * 24),  # sustained 32% 24h EWMA -> 22.3% ROE -> MUST ACCEPT
    ]
    res = spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        data_root=tmp_path,
        cfg=cfg,
        now_ms=t0,
        markets=mkts,
        book_fetcher=books,
        hlp_summary=(11.90, 150_000_000.0),
    )
    assert "SOL" not in res["state"]["positions"]
    assert "ZEC" not in res["state"]["positions"]
    assert "ETH" in res["state"]["positions"]
    assert res["state"]["gate_rejections"].get("roe_hurdle", 0) >= 2


def test_spot_perp_passive_maker_alo_exit_for_underwater_roe_positions(tmp_path: Path) -> None:
    """Underwater-ROE open position (< Tier-0) unwinds via passive Maker ALO (defers if crossed, never taker churn)."""
    _write_live_tier0(tmp_path, tier0_apr_pct=11.24, hlp_apr_pct=11.90)
    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True, exist_ok=True)
    t0 = _ts_h(0)
    # Seed existing open BTC position already held 30h at 2.32x lev (1.43x cap lock)
    (sp_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 100_000.0,
                "hlp_reserve_usd": 10_000.0,
                "free_cash_usd": 75_690.0,
                "swept_treasury_usd": 0.0,
                "last_tick_ms": t0,
                "ewma_24h_apr_by_symbol": {"BTC": {"val": 9.79, "last_ms": t0, "samples": 24}},
                "positions": {
                    "BTC": {
                        "base_symbol": "BTC",
                        "spot_pair": "@142",
                        "spot_token": "UBTC",
                        "asset_tier": "Crypto - Large Cap",
                        "direction": "forward",
                        "qty": 0.1,
                        "entry_spot_px": 100_000.0,
                        "entry_perp_px": 100_000.0,
                        "last_spot_px": 100_000.0,
                        "last_perp_px": 100_000.0,
                        "spot_notional_usd": 10_000.0,
                        "spot_collateral_usd": 10_000.0,
                        "perp_notional_usd": 10_000.0,
                        "perp_margin_usd": 4_310.0,
                        "max_leverage": 40,
                        "hours_held": 30.0,
                        "opened_ms": t0 - 30 * 3_600_000,
                        "last_accrual_ms": t0,
                        "entry_cost_usd": 5.5,
                        "cum_cost_usd": 5.5,
                        "cum_funding_usd": 20.0,
                        "cum_basis_mtm_usd": 0.0,
                        "payback_achieved": True,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    btc_mkt = [
        {
            "base_symbol": "BTC",
            "spot_pair": "@142",
            "spot_token": "UBTC",
            "quote_token": "USDC",
            "is_proxy_hedge": False,
            "only_isolated": False,
            "max_leverage": 40,
            "spot_mid_px": 100_000.0,
            "perp_mark_px": 100_000.0,
            "perp_oracle_px": 100_000.0,
            "funding_rate_h": 9.79 / (spa.HOURS_PER_YEAR * 100.0),
            "spot_day_vol_usd": 50_000_000.0,
            "perp_day_vol_usd": 200_000_000.0,
            "perp_oi_usd": 100_000_000.0,
        }
    ]
    # Even with use_alo_maker_execution=False, underwater ROE exit MUST force passive Maker ALO!
    cfg = spa.SpotPerpPaperConfig(
        use_alo_maker_execution=False,
        enable_passive_underwater_roe_exit=True,
        require_capital_adjusted_hurdle=True,
        exit_confirm_ticks=2,
        min_streak_spacing_hours=0.5,
        min_hold_hours_before_soft_exit=24.0,
        enable_yield_bearing_collateral=False,
    )
    # 1st underwater tick -> confirms streak=1, stays open
    r1 = spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        data_root=tmp_path,
        cfg=cfg,
        now_ms=t0 + 1 * 3_600_000,
        markets=btc_mkt,
        book_fetcher=lambda _k: ([(99_995.0, 5.0)], [(100_005.0, 5.0)]),
        hlp_summary=(11.90, 150_000_000.0),
    )
    assert "BTC" in r1["state"]["positions"]
    assert r1["state"]["positions"]["BTC"]["live_locked_roe_apr_pct"] == pytest.approx(6.84, abs=0.1)

    # 2nd underwater tick with CROSSED book -> MUST defer rather than crossing as Taker!
    r2_crossed = spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        data_root=tmp_path,
        cfg=cfg,
        now_ms=t0 + 2 * 3_600_000,
        markets=btc_mkt,
        book_fetcher=lambda _k: ([(100_010.0, 5.0)], [(100_000.0, 5.0)]),
        hlp_summary=(11.90, 150_000_000.0),
    )
    assert "BTC" in r2_crossed["state"]["positions"]
    assert not any(t["action"] == "CLOSE" for t in r2_crossed["trades_this_tick"])

    # 3rd underwater tick with healthy book -> closes cleanly via passive Maker ALO!
    r3_alo = spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        data_root=tmp_path,
        cfg=cfg,
        now_ms=t0 + 3 * 3_600_000,
        markets=btc_mkt,
        book_fetcher=lambda _k: ([(99_995.0, 5.0)], [(100_005.0, 5.0)]),
        hlp_summary=(11.90, 150_000_000.0),
    )
    assert "BTC" not in r3_alo["state"]["positions"]
    close_tr = [t for t in r3_alo["trades_this_tick"] if t["action"] == "CLOSE"][0]
    assert close_tr["execution_mode"] == "ALO"
    assert close_tr["tif"] == "Alo"
    assert close_tr["reason"].startswith("underwater_roe_passive_exit(")


def test_spot_perp_khype_hyperlend_composite_collateral_loop_and_equity_conservation(tmp_path: Path) -> None:
    """P1 #7 kHYPE/HyperLend loop cuts capital_lock_multiplier from 1.43x to 1.10x and conserves equity exactly."""
    _write_live_tier0(tmp_path, tier0_apr_pct=11.24, hlp_apr_pct=11.90)
    (tmp_path / "hl_hyperevm_yield_stack").mkdir(parents=True, exist_ok=True)
    (tmp_path / "hl_hyperevm_yield_stack" / "snapshot.json").write_text(
        json.dumps({"inputs": {"khype_apy_pct": 3.2, "hyperlend_borrow_apr_pct": 4.2}}),
        encoding="utf-8",
    )
    t0 = _ts_h(0)
    hype_mkt = [
        {
            "base_symbol": "HYPE",
            "spot_pair": "@107",
            "spot_token": "HYPE",
            "quote_token": "USDC",
            "is_proxy_hedge": False,
            "only_isolated": False,
            "max_leverage": 10,
            "spot_mid_px": 25.0,
            "perp_mark_px": 25.0,
            "perp_oracle_px": 25.0,
            "funding_rate_h": 21.0 / (spa.HOURS_PER_YEAR * 100.0),  # 21% APR: blocked at 1.43x, unlocked by 1.10x kHYPE loop!
            "funding_history": [21.0 / (spa.HOURS_PER_YEAR * 100.0)] * 24,
            "spot_day_vol_usd": 30_000_000.0,
            "perp_day_vol_usd": 120_000_000.0,
            "perp_oi_usd": 80_000_000.0,
        }
    ]
    books = lambda _k: ([(24.999, 10_000.0)], [(25.001, 10_000.0)])

    base_kw = dict(
        min_clean_streak=1,
        enforce_settlement_window=False,
        enforce_half_life_gate=False,
        enforce_pre_settlement_ewma_filter=False,
        require_7d_funding_stability=False,
        require_hlp_hurdle=True,
        require_capital_adjusted_hurdle=True,
        include_hlp_in_capital_hurdle=True,
        use_24h_ewma_roe_hurdle=True,
        hurdle_amortization_days=7.0,
        locked_roe_buffer_apr_pct=2.0,
        target_perp_leverage=2.3,
        liquid_pair_perp_leverage=2.3,
        enable_yield_bearing_collateral=True,
    )

    # Without kHYPE loop: 1.435x capital lock -> 21% nominal fails ~22.6% hurdle
    res_no_loop = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "sp_no_loop",
        data_root=tmp_path,
        cfg=spa.SpotPerpPaperConfig(**base_kw, enable_khype_collateral_loop=False),
        now_ms=t0,
        markets=hype_mkt,
        book_fetcher=books,
        hlp_summary=(11.90, 150_000_000.0),
    )
    assert "HYPE" not in res_no_loop["state"]["positions"]

    # With kHYPE/HyperLend loop: 1.10x capital lock -> opens HYPE cleanly with ~20.7% Gross ROE!
    loop_dir = tmp_path / "sp_loop"
    cfg_loop = spa.SpotPerpPaperConfig(**base_kw, enable_khype_collateral_loop=True, khype_loop_max_ltv=0.60, khype_loop_own_margin_floor=0.10)
    r0 = spa.run_spot_perp_paper_tick(
        state_dir=loop_dir,
        data_root=tmp_path,
        cfg=cfg_loop,
        now_ms=t0,
        markets=hype_mkt,
        book_fetcher=books,
        hlp_summary=(11.90, 150_000_000.0),
    )
    assert "HYPE" in r0["state"]["positions"]
    pos0 = r0["state"]["positions"]["HYPE"]
    assert pos0["khype_collateral_loop"] is True
    assert 1.05 <= pos0["capital_lock_multiplier"] <= 1.15
    assert 0.20 <= pos0["khype_cdp_ltv"] <= 0.60
    assert pos0["khype_staking_apr_pct"] == pytest.approx(3.2)
    assert pos0["khype_borrow_apr_pct"] == pytest.approx(4.2)
    assert pos0["gross_locked_roe_apr_pct"] > 19.5
    assert sum(r0["state"]["risk_telemetry"]["venue_breakdown_usd"].values()) == pytest.approx(r0["state"]["equity_usd"], abs=0.05)

    # Accrue 24h -> credits staking yield AND deducts HyperLend borrow cost, conserving equity exactly
    r1 = spa.run_spot_perp_paper_tick(
        state_dir=loop_dir,
        data_root=tmp_path,
        cfg=cfg_loop,
        now_ms=t0 + 24 * 3_600_000,
        markets=hype_mkt,
        book_fetcher=books,
        hlp_summary=(11.90, 150_000_000.0),
    )
    st1 = r1["state"]
    pos1 = st1["positions"]["HYPE"]
    assert pos1["cum_collateral_yield_usd"] > 0.0
    assert pos1["cum_khype_borrow_cost_usd"] > 0.0
    assert pos1["cum_net_collateral_yield_usd"] == pytest.approx(
        pos1["cum_collateral_yield_usd"] - pos1["cum_khype_borrow_cost_usd"], abs=1e-3
    )
    exp_eq1 = (
        100_000.0
        + st1["cum_funding_usd"]
        + st1["cum_hlp_yield_usd"]
        + st1["cum_collateral_yield_usd"]
        + st1["cum_idle_yield_usd"]
        + st1["cum_basis_mtm_usd"]
        - st1["cum_costs_usd"]
    )
    assert st1["equity_usd"] == pytest.approx(exp_eq1, abs=0.05)

    # Emergency flip closes HYPE & repays HyperLend CDP debt -> equity STILL conserved to the penny!
    hype_flip = [{**hype_mkt[0], "funding_rate_h": -80.0 / (spa.HOURS_PER_YEAR * 100.0)}]
    r2 = spa.run_spot_perp_paper_tick(
        state_dir=loop_dir,
        data_root=tmp_path,
        cfg=cfg_loop,
        now_ms=t0 + 28 * 3_600_000,
        markets=hype_flip,
        book_fetcher=books,
        hlp_summary=(11.90, 150_000_000.0),
    )
    st2 = r2["state"]
    assert st2["positions"] == {}
    exp_eq2 = (
        100_000.0
        + st2["cum_funding_usd"]
        + st2["cum_hlp_yield_usd"]
        + st2["cum_collateral_yield_usd"]
        + st2["cum_idle_yield_usd"]
        + st2["cum_basis_mtm_usd"]
        - st2["cum_costs_usd"]
    )
    assert st2["equity_usd"] == pytest.approx(exp_eq2, abs=0.05)


# ---------------------------------------------------------------------------
# 3. CEXxDEX, Cross-DEX, HIP-3: $2k TWAP + Maker ALO First Leg + 24h Hysteresis + Universal Idle Sweep
# ---------------------------------------------------------------------------


def test_cex_dex_and_cross_dex_2k_twap_maker_alo_first_leg_and_venue_cap(tmp_path: Path) -> None:
    """Thin HL book rejected on $10k dual-taker unlocks cleanly under $2k TWAP + Maker ALO first leg."""
    t0 = _ts_h(0)

    # HL book has $1,000 at BBO then 18 bps gap (dual-taker fails at $10k AND at $2k!),
    # while OKX & Lighter books have $20,000 at 0.5 bps half-spread -> Maker ALO first leg on HL unlocks!
    def _book(venue: str, _sym: str, _coin: str = ""):
        if venue == "hyperliquid":
            return [(99.99, 10.0), (99.80, 500.0)], [(100.01, 10.0), (100.20, 500.0)]
        return [(99.995, 200.0)], [(100.005, 200.0)]

    hl_q = {"ARB": _q("hyperliquid", "ARB", 100.0, 80.0)}
    okx_q = {"ARB": _q("okx", "ARB", 100.0, 0.0, raw_sym="ARB-USDT-SWAP")}
    lt_q = {"ARB": _q("lighter", "ARB", 100.0, 0.0)}

    # CEXxDEX: $10k dual-taker fails L2 slippage
    r_cxd_10k = cxd.run_cex_dex_paper_tick(
        None,
        state_dir=tmp_path / "cxd_10k",
        cfg=cxd.CexDexPaperConfig(
            slot_notional_usd=10_000.0,
            child_clip_usd=0.0,
            use_hl_maker_fee=False,
            use_passive_alo=False,
            enable_maker_first_legging=False,
            max_l2_slip_bps=4.0,
            min_persistence_ticks=1,
            use_ewma_entry_gate=False,
            enforce_cex_settlement_clock=False,
        ),
        now_ms=t0,
        hl_quotes=hl_q,
        cex_quotes_by_venue={"okx": okx_q},
        book_fetcher=_book,
    )
    assert "ARB" not in r_cxd_10k["state"]["positions"]
    assert r_cxd_10k["state"]["gate_rejections"].get("l2_slippage", 0) >= 1

    # CEXxDEX: $2,000 TWAP child clip + Maker ALO first leg on HL + subslot LVR 0.5 bps (8.0 bps RT) -> UNLOCKED!
    cfg_cxd_2k = cxd.CexDexPaperConfig(
        slot_notional_usd=10_000.0,
        child_clip_usd=2_000.0,
        use_hl_maker_fee=True,
        use_maker_fees=True,
        cex_maker_fee_bps=1.5,
        rebalance_drag_bps=0.5,
        use_passive_alo=True,
        enable_maker_first_legging=True,
        maker_subslot_lvr_bps=0.5,
        max_single_cex_venue_share=0.25,
        max_l2_slip_bps=4.0,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        enforce_cex_settlement_clock=False,
    )
    assert 2.0 * cfg_cxd_2k.one_way_total_bps == pytest.approx(8.0)
    r_cxd_2k = cxd.run_cex_dex_paper_tick(
        None,
        state_dir=tmp_path / "cxd_2k",
        cfg=cfg_cxd_2k,
        now_ms=t0,
        hl_quotes=hl_q,
        cex_quotes_by_venue={"okx": okx_q},
        book_fetcher=_book,
    )
    assert "ARB" in r_cxd_2k["state"]["positions"]
    pos_cxd = r_cxd_2k["state"]["positions"]["ARB"]
    assert pos_cxd["leg_notional_usd"] == pytest.approx(2_000.0)
    assert pos_cxd["maker_first_leg"] == "hyperliquid"
    # H3: Maker-first on HL + market hedge on CEX charges CEX taker fee (5.0) + HL maker (1.5) + LVR (0.5) + rebal (0.5) = 7.5 bps
    assert pos_cxd["entry_one_way_fee_bps"] == pytest.approx(7.5)
    assert pos_cxd["entry_exec_slip_bps"] == pytest.approx(0.5, abs=0.05)
    assert pos_cxd["cex_margin_usd"] <= r_cxd_2k["state"]["equity_usd"] * 0.25

    # Cross-DEX: $2,000 TWAP child clip + Maker ALO first leg on HL (+ 0.5 bps LVR) + 0 bps Lighter hedge -> UNLOCKED!
    r_cdx_2k = cdx.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=tmp_path / "cdx_2k",
        cfg=cdx.CrossDexPaperConfig(
            slot_notional_usd=5_000.0,
            child_clip_usd=2_000.0,
            per_leg_leverage=2.0,
            use_hl_maker_fee=True,
            use_passive_alo=True,
            enable_maker_first_legging=True,
            maker_subslot_lvr_bps=0.5,
            max_l2_slip_bps=5.0,
            min_persistence_ticks=1,
            use_ewma_entry_gate=False,
        ),
        now_ms=t0,
        hl_quotes=hl_q,
        lighter_quotes=lt_q,
        extended_quotes={},
        book_fetcher=_book,
    )
    assert "ARB" in r_cdx_2k["state"]["positions"]
    pos_cdx = r_cdx_2k["state"]["positions"]["ARB"]
    assert pos_cdx["leg_notional_usd"] == pytest.approx(2_000.0)
    assert pos_cdx["maker_first_leg"] == "hyperliquid"
    assert pos_cdx["margin_locked_usd"] == pytest.approx(2_000.0)


def test_cross_dex_cex_dex_and_hip3_24h_min_hold_ewma_hysteresis_and_hip3_invariants(tmp_path: Path) -> None:
    """None of Cross-DEX, CEXxDEX, or HIP-3 exit prematurely during <24h hold on 1-6h dips while 24h EWMA > 0."""
    t0 = _ts_h(0)
    tight = lambda *_a, **_kw: ([(99.995, 5_000.0)], [(100.005, 5_000.0)])

    # 1) Cross-DEX: 6 consecutive hours at -10% APR while hours_held < 24h and 24h EWMA > 0 -> MUST HOLD!
    cdx_cfg = cdx.CrossDexPaperConfig(
        entry_apr_pct=22.0,
        exit_apr_pct=-12.0,
        hard_flip_apr_pct=-25.0,
        emergency_flip_apr_pct=-50.0,
        exit_ewma_apr_threshold=-3.0,
        exit_ewma_half_life_hours=24.0,
        min_hold_hours_before_soft_exit=24.0,
        enable_two_tier_exit_hysteresis=True,
        hysteresis_min_neg_hours=5,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
    )
    cdx.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=tmp_path / "cdx_h",
        cfg=cdx_cfg,
        now_ms=t0,
        hl_quotes={"SOL": _q("hyperliquid", "SOL", 100.0, 50.0)},
        lighter_quotes={"SOL": _q("lighter", "SOL", 100.0, 0.0)},
        extended_quotes={},
        book_fetcher=tight,
    )
    for h in range(1, 7):
        r_cd = cdx.run_cross_dex_paper_tick(
            None,  # type: ignore[arg-type]
            state_dir=tmp_path / "cdx_h",
            cfg=cdx_cfg,
            now_ms=t0 + h * 3_600_000,
            hl_quotes={"SOL": _q("hyperliquid", "SOL", 100.0, -10.0)},
            lighter_quotes={"SOL": _q("lighter", "SOL", 100.0, 0.0)},
            extended_quotes={},
            book_fetcher=tight,
        )
        assert "SOL" in r_cd["state"]["positions"]

    # 2) CEXxDEX: 6 consecutive hours at -10% APR while hours_held < 24h -> MUST HOLD!
    cxd_cfg = cxd.CexDexPaperConfig(
        entry_apr_pct=22.0,
        exit_apr_pct=-12.0,
        hard_flip_apr_pct=-25.0,
        emergency_flip_apr_pct=-50.0,
        exit_ewma_apr_threshold=-3.0,
        exit_ewma_half_life_hours=24.0,
        min_hold_hours_before_soft_exit=24.0,
        enable_two_tier_exit_hysteresis=True,
        hysteresis_min_neg_hours=5,
        min_persistence_ticks=1,
        use_maker_fees=True,
        cex_maker_fee_bps=1.5,
        rebalance_drag_bps=0.5,
        maker_subslot_lvr_bps=0.5,
        enable_maker_first_legging=True,
        max_payback_hours=36.0,
        use_ewma_entry_gate=False,
        enforce_cex_settlement_clock=False,
    )
    r_cx0 = cxd.run_cex_dex_paper_tick(
        None,
        state_dir=tmp_path / "cxd_h",
        cfg=cxd_cfg,
        now_ms=t0,
        hl_quotes={"SOL": _q("hyperliquid", "SOL", 100.0, 50.0)},
        cex_quotes_by_venue={"okx": {"SOL": _q("okx", "SOL", 100.0, 0.0, raw_sym="SOL-USDT-SWAP")}},
        book_fetcher=tight,
    )
    assert "SOL" in r_cx0["state"]["positions"]
    for h in range(1, 7):
        r_cx = cxd.run_cex_dex_paper_tick(
            None,
            state_dir=tmp_path / "cxd_h",
            cfg=cxd_cfg,
            now_ms=t0 + h * 3_600_000,
            hl_quotes={"SOL": _q("hyperliquid", "SOL", 100.0, -10.0)},
            cex_quotes_by_venue={"okx": {"SOL": _q("okx", "SOL", 100.0, 0.0, raw_sym="SOL-USDT-SWAP")}},
            book_fetcher=tight,
        )
        assert "SOL" in r_cx["state"]["positions"]

    # 3) HIP-3: holds through 6h dip at -15% (<24h hold, 24h EWMA > 0), preserves onlyIsolated 0.5x & oracle div 35 bps exit!
    def _mk_hip3(short_apr: float, *, ora_px: float = 100.0, only_iso: bool = True) -> list[hip3.Hip3BuilderMarket]:
        return [
            hip3.Hip3BuilderMarket("xyz", "TradeXYZ", "xyz:NVDA", "NVDA", 100.0, ora_px, 0.0, short_apr / 876_000.0, short_apr, 8e6, 5e6, only_iso, 20, growth_mode=True),
            hip3.Hip3BuilderMarket("io", "IO", "io:NVDA", "NVDA", 100.0, 100.0, 0.0, 0.0, 0.0, 8e6, 5e6, False, 20, growth_mode=True),
        ]

    h3_cfg = h3p.Hip3PaperConfig(
        entry_apr_pct=20.0,
        exit_apr_pct=-12.0,
        hard_flip_apr_pct=-25.0,
        emergency_flip_apr_pct=-50.0,
        exit_ewma_apr_threshold=-3.0,
        exit_ewma_half_life_hours=24.0,
        min_hold_hours_before_soft_exit=24.0,
        enable_two_tier_exit_hysteresis=True,
        hysteresis_min_neg_hours=5,
        min_clean_streak=1,
        use_ewma_entry_gate=False,
        block_off_hours_entries=False,
        defer_off_hours_soft_exits=False,
    )
    r_h0 = h3p.run_hip3_paper_tick(None, state_dir=tmp_path / "h3_h", cfg=h3_cfg, now_ms=t0, markets=_mk_hip3(45.0), book_fetcher=tight)
    assert "NVDA" in r_h0["state"]["positions"]
    # HIP-3 invariant: onlyIsolated scales leg notional by 0.5x ($2,500) & independent split margin
    assert r_h0["state"]["positions"]["NVDA"]["leg_notional_usd"] == pytest.approx(2_500.0)
    assert r_h0["state"]["positions"]["NVDA"]["margin_locked_usd"] == pytest.approx(2_500.0)

    for h in range(1, 7):
        r_hh = h3p.run_hip3_paper_tick(None, state_dir=tmp_path / "h3_h", cfg=h3_cfg, now_ms=t0 + h * 3_600_000, markets=_mk_hip3(-15.0), book_fetcher=tight)
        assert "NVDA" in r_hh["state"]["positions"]

    # HIP-3 invariant: oracle divergence > 35 bps (e.g. 50 bps) still triggers immediate oracle_divergence exit!
    r_ora = h3p.run_hip3_paper_tick(None, state_dir=tmp_path / "h3_h", cfg=h3_cfg, now_ms=t0 + 7 * 3_600_000, markets=_mk_hip3(45.0, ora_px=100.50), book_fetcher=tight)
    assert "NVDA" not in r_ora["state"]["positions"]
    assert r_ora["trades"][-1]["exit_reason"] == "oracle_divergence"


def test_universal_tier0_idle_cash_sweep_across_all_four_sleeves_and_analytics_risk(tmp_path: Path) -> None:
    """All 4 sleeves (Boros, CEXxDEX, Cross-DEX, HIP-3) earn idempotent live Tier-0 APR on idle cash with zero drag."""
    _write_live_tier0(tmp_path, tier0_apr_pct=11.24, hlp_apr_pct=11.90)
    t0 = _ts_h(0)
    t1 = t0 + 24 * 3_600_000
    t1_dup = t1 + 600_000  # +10m same hour -> idempotent, zero double accrual!

    cases = [
        ("hl_boros_paper", "boros_paper", 25_000.0),
        ("hl_cex_dex_paper", "cex_dex_paper", 100_000.0),
        ("hl_cross_dex_paper", "cross_dex_paper", 50_000.0),
        ("hl_hip3_paper", "hip3_paper", 50_000.0),
    ]
    overview: dict[str, Any] = {}
    for folder, key, start_cap in cases:
        sdir = tmp_path / folder
        if key == "boros_paper":
            b_cfg = bp.BorosPaperConfig(starting_capital_usd=start_cap, idle_cash_lending_apr_pct=None, enable_idle_cash_sweep=True)
            bp.run_boros_paper_tick(state_dir=sdir, cfg=b_cfg, now_ms=t0, snapshot={"observed_at_ms": t0, "markets": []}, data_root=tmp_path)
            r1 = bp.run_boros_paper_tick(state_dir=sdir, cfg=b_cfg, now_ms=t1, snapshot={"observed_at_ms": t1, "markets": []}, data_root=tmp_path)
            r_dup = bp.run_boros_paper_tick(state_dir=sdir, cfg=b_cfg, now_ms=t1_dup, snapshot={"observed_at_ms": t1_dup, "markets": []}, data_root=tmp_path)
        elif key == "cex_dex_paper":
            c_cfg = cxd.CexDexPaperConfig(starting_capital_usd=start_cap, idle_cash_lending_apr_pct=None)
            cxd.run_cex_dex_paper_tick(None, state_dir=sdir, cfg=c_cfg, now_ms=t0, hl_quotes={}, cex_quotes_by_venue={"okx": {}, "bybit": {}, "binance": {}})
            r1 = cxd.run_cex_dex_paper_tick(None, state_dir=sdir, cfg=c_cfg, now_ms=t1, hl_quotes={}, cex_quotes_by_venue={"okx": {}, "bybit": {}, "binance": {}})
            r_dup = cxd.run_cex_dex_paper_tick(None, state_dir=sdir, cfg=c_cfg, now_ms=t1_dup, hl_quotes={}, cex_quotes_by_venue={"okx": {}, "bybit": {}, "binance": {}})
        elif key == "cross_dex_paper":
            x_cfg = cdx.CrossDexPaperConfig(starting_capital_usd=start_cap, idle_cash_lending_apr_pct=None)
            cdx.run_cross_dex_paper_tick(None, state_dir=sdir, cfg=x_cfg, now_ms=t0, hl_quotes={}, lighter_quotes={}, extended_quotes={})  # type: ignore[arg-type]
            r1 = cdx.run_cross_dex_paper_tick(None, state_dir=sdir, cfg=x_cfg, now_ms=t1, hl_quotes={}, lighter_quotes={}, extended_quotes={})  # type: ignore[arg-type]
            r_dup = cdx.run_cross_dex_paper_tick(None, state_dir=sdir, cfg=x_cfg, now_ms=t1_dup, hl_quotes={}, lighter_quotes={}, extended_quotes={})  # type: ignore[arg-type]
        else:
            h_cfg = h3p.Hip3PaperConfig(starting_capital_usd=start_cap, idle_cash_lending_apr_pct=None)
            h3p.run_hip3_paper_tick(None, state_dir=sdir, cfg=h_cfg, now_ms=t0, markets=[])
            r1 = h3p.run_hip3_paper_tick(None, state_dir=sdir, cfg=h_cfg, now_ms=t1, markets=[])
            r_dup = h3p.run_hip3_paper_tick(None, state_dir=sdir, cfg=h_cfg, now_ms=t1_dup, markets=[])

        st1 = r1["state"]
        expected_24h = start_cap * (11.24 / 100.0) * (24.0 / 8_760.0)
        assert st1["reserve_apr_pct"] == pytest.approx(11.24, abs=1e-2), key
        assert st1["reserve_yield_usd"] == pytest.approx(expected_24h, abs=0.02), key
        assert st1["idle_cash_yield_usd"] == pytest.approx(expected_24h, abs=0.02), key
        assert st1["cum_idle_yield_usd"] == pytest.approx(expected_24h, abs=0.02), key
        assert st1["cum_tier0_lending_yield_usd"] == pytest.approx(expected_24h, abs=0.02), key
        assert st1["equity_usd"] == pytest.approx(start_cap + expected_24h, abs=0.02), key
        assert st1["idle_cash_usd"] == pytest.approx(st1["equity_usd"], abs=0.05), key
        assert st1["swept_treasury_usd"] == pytest.approx(st1["equity_usd"], abs=0.05), key
        assert st1["free_cash_usd"] == pytest.approx(0.0, abs=1e-4), key
        assert r_dup["status"] == "duplicate_hour_skipped", key
        assert r_dup["state"]["equity_usd"] == pytest.approx(st1["equity_usd"], abs=1e-4), key
        overview[key] = st1

    # Verify hl_analytics_risk extract_sleeve_cash_and_sweep & _compute_row_idle_cash_and_capital_eff report ZERO drag!
    rid_map = {
        "boros_paper": "boros_paper",
        "cex_dex_paper": "cex_dex_paper",
        "cross_dex_paper": "cross_dex",
        "hip3_paper": "hip3_paper",
    }
    for key, rid in rid_map.items():
        st1 = overview[key]
        cash_info = risk.extract_sleeve_cash_and_sweep(
            st1, eq=st1["equity_usd"], locked=0.0, tier0_apr=11.24
        )
        assert cash_info["uninvested_cash_usd"] == pytest.approx(0.0, abs=0.05), key
        assert cash_info["foregone_tier0_yield_usd_per_day"] == pytest.approx(0.0, abs=1e-4), key
        assert cash_info["reserve_sweep_enabled"] is True, key
        assert cash_info["reserve_apr_pct"] == pytest.approx(11.24, abs=1e-2), key
        assert cash_info["reserve_yield_usd"] > 5.0, key
        idle_drag, cap_eff = risk._compute_row_idle_cash_and_capital_eff(tmp_path, rid, tier0_apr=11.24)
        assert idle_drag is not None and cap_eff is not None, key
        assert idle_drag["uninvested_cash_usd"] == pytest.approx(0.0, abs=0.05), key
        assert idle_drag["idle_cash_drag_usd_per_day"] == pytest.approx(0.0, abs=1e-4), key

    # Verify hl_payback credits swept Tier-0 reserve & yield on cross_dex_paper, hip3_paper, cex_dex_paper
    payback = pb.build_payback_payload(tmp_path, overview=overview, now_utc=datetime(2026, 12, 8, 15, 0, tzinfo=timezone.utc))
    by_sid = {s["strategy_id"]: s for s in payback["strategies"]}
    for sid in ("cross_dex_paper", "hip3_paper", "cex_dex_paper"):
        assert by_sid[sid]["reserve_notional_usd"] > 49_000.0
        assert by_sid[sid]["earned_carry_usd"] > 10.0
        assert by_sid[sid]["gross_carry_per_day_usd"] > 10.0


# ---------------------------------------------------------------------------
# 4. Adversarial Review Remediation Regressions (H2, H3, H4, M1, M4, M5, M7, M9, L6)
# ---------------------------------------------------------------------------


def test_h2_m1_m5_khype_cdp_ltv_repay_liquidation_guard_venue_conservation_and_sanitization(tmp_path: Path) -> None:
    """H2/M1/M5: kHYPE CDP repays LTV > 0.65 from excess perp margin, liquidates unrecoverable >= 0.80,
    conserves non-negative venue_breakdown_usd == equity_usd, loads eff_data_root snapshots, and sanitizes state."""
    # Write custom HyperEVM snapshot under tmp_path (data_root=None -> eff_data_root = state_dir.parent!)
    (tmp_path / "hl_hyperevm_defi").mkdir(parents=True, exist_ok=True)
    (tmp_path / "hl_hyperevm_defi" / "snapshot.json").write_text(
        json.dumps(
            {
                "tier0_lending_apr_pct": 11.24,
                "hlp_apr_pct": 11.90,
                "khype_apr_pct": 3.45,
                "hyperlend_usdc_borrow_apr_pct": 5.25,
            }
        ),
        encoding="utf-8",
    )
    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True, exist_ok=True)
    t0 = _ts_h(0)

    # M5: State sanitization on corrupted/NaN/negative ewma_24h, cum_khype_borrow_cost_usd, khype_borrowed_margin_usd
    corrupted_state = {
        "starting_capital_usd": 100_000.0,
        "equity_usd": 100_000.0,
        "hlp_reserve_usd": 0.0,
        "free_cash_usd": 89_000.0,
        "swept_treasury_usd": 0.0,
        "cum_khype_borrow_cost_usd": -42.0,
        "last_tick_ms": t0,
        "ewma_24h_apr_by_symbol": {
            "HYPE": {"val": 28.0, "last_ms": t0, "samples": 24},
            "BAD": {"val": float("nan"), "last_ms": "oops"},
        },
        "positions": {
            "HYPE": {
                "base_symbol": "HYPE",
                "spot_pair": "@107",
                "spot_token": "HYPE",
                "asset_tier": "Crypto - Large Cap",
                "direction": "forward",
                "qty": 500.0,
                "entry_spot_px": 20.0,
                "entry_perp_px": 20.0,
                "last_spot_px": 20.0,
                "last_perp_px": 20.0,
                "spot_notional_usd": 10_000.0,
                "spot_collateral_usd": 10_000.0,
                "perp_notional_usd": 10_000.0,
                "perp_margin_usd": 4_500.0,  # $3,500 borrowed + $1,000 own margin -> net own equity = $11,000
                "khype_collateral_loop": True,
                "khype_borrowed_margin_usd": 3_500.0,
                "cum_khype_borrow_cost_usd": -9.0,
                "max_leverage": 10,
                "hours_held": 24.0,
                "opened_ms": t0 - 24 * 3_600_000,
                "last_accrual_ms": t0,
                "entry_cost_usd": 5.5,
                "cum_cost_usd": 5.5,
                "cum_funding_usd": 30.0,
                "cum_basis_mtm_usd": 0.0,
                "payback_achieved": True,
            }
        },
    }
    (sp_dir / "state.json").write_text(json.dumps(corrupted_state, allow_nan=True), encoding="utf-8")

    def _mk_hype_mkt(px: float, apr: float = 28.0) -> list[dict[str, Any]]:
        return [
            {
                "base_symbol": "HYPE",
                "spot_pair": "@107",
                "spot_token": "HYPE",
                "quote_token": "USDC",
                "is_proxy_hedge": False,
                "only_isolated": False,
                "max_leverage": 10,
                "spot_mid_px": px,
                "perp_mark_px": px,
                "perp_oracle_px": px,
                "funding_rate_h": apr / (spa.HOURS_PER_YEAR * 100.0),
                "spot_day_vol_usd": 50_000_000.0,
                "perp_day_vol_usd": 150_000_000.0,
                "perp_oi_usd": 80_000_000.0,
                "funding_history": [apr / (spa.HOURS_PER_YEAR * 100.0)] * 24,
            }
        ]

    books = lambda _sym: ([(19.99, 10_000.0)], [(20.01, 10_000.0)])
    cfg = spa.SpotPerpPaperConfig(
        enable_khype_collateral_loop=True,
        khype_loop_max_ltv=0.60,
        khype_loop_repay_ltv=0.65,
        khype_loop_liq_ltv=0.80,
        enable_yield_bearing_collateral=True,
        enable_treasury_auto_sweep=False,
        hlp_reserve_share=0.0,
        require_hlp_hurdle=False,
        max_tick_nav_jump_pct=0.0,  # disable NAV clamp so sharp -50% spot crash processes cleanly
    )

    # Tick 1 (+1h) at $20.0: verify M5 sanitization, eff_data_root rate loading (5.25% borrow), M1 venue conservation
    t1 = t0 + 3_600_000
    r1 = spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        data_root=None,  # MUST resolve eff_data_root == tmp_path!
        cfg=cfg,
        now_ms=t1,
        markets=_mk_hype_mkt(20.0),
        book_fetcher=books,
        hlp_summary=(11.90, 150_000_000.0),
    )
    st1 = r1["state"]
    assert "BAD" not in st1["ewma_24h_apr_by_symbol"]
    assert st1["cum_khype_borrow_cost_usd"] >= 0.0
    pos1 = st1["positions"]["HYPE"]
    assert pos1["khype_borrow_apr_pct"] == pytest.approx(5.25, abs=1e-2)
    assert pos1["cum_khype_borrow_cost_usd"] > 0.0
    # M1: venue_breakdown_usd MUST have zero negative values and sum == equity_usd; gross debt in risk_telemetry
    vb1 = st1["risk_telemetry"]["venue_breakdown_usd"]
    assert "HyperLend CDP Debt" not in vb1
    assert all(v >= 0.0 for v in vb1.values())
    assert sum(vb1.values()) == pytest.approx(st1["equity_usd"], abs=0.05)
    assert st1["risk_telemetry"]["khype_cdp_debt_usd"] == pytest.approx(3_500.0, abs=0.05)

    # Tick 2 (+2h): HYPE drops -50% ($20 -> $10)! Spot drops $10k -> $5k, short perp gains +$5k (perp_margin ~$9,500).
    # Raw LTV = $3,500 / $5,000 = 0.70 > khype_loop_repay_ltv (0.65)!
    # H2 Step 3 MUST withdraw excess short-perp margin to repay debt to <= 0.60 * $5,000 = $3,000 with EXACT equity conservation!
    t2 = t1 + 3_600_000
    eq_before_crash = st1["equity_usd"]
    books_10 = lambda _sym: ([(9.99, 20_000.0)], [(10.01, 20_000.0)])
    r2 = spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        data_root=None,
        cfg=cfg,
        now_ms=t2,
        markets=_mk_hype_mkt(10.0),
        book_fetcher=books_10,
        hlp_summary=(11.90, 150_000_000.0),
    )
    st2 = r2["state"]
    assert "HYPE" in st2["positions"]
    pos2 = st2["positions"]["HYPE"]
    assert pos2["khype_cdp_ltv"] <= 0.6001
    assert pos2["khype_borrowed_margin_usd"] <= 3_000.5
    assert any(tr["action"] == "KHYPE_CDP_REPAY" for tr in r2["trades_this_tick"])
    # Equity conservation: delta-neutral spot (-$5k) + short perp (+$5k) + 1h carry -> equity unchanged within $5
    assert st2["equity_usd"] == pytest.approx(eq_before_crash, abs=5.0)
    vb2 = st2["risk_telemetry"]["venue_breakdown_usd"]
    assert all(v >= 0.0 for v in vb2.values())
    assert sum(vb2.values()) == pytest.approx(st2["equity_usd"], abs=0.05)

    # H2 Step 4: Unrecoverable CDP LTV >= 0.80 (no excess perp margin, zero free cash) -> forced liquidation guard close!
    sp_liq_dir = tmp_path / "hl_spot_perp_liq"
    sp_liq_dir.mkdir(parents=True, exist_ok=True)
    (sp_liq_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 10_000.0,
                "equity_usd": 6_500.0,
                "hlp_reserve_usd": 0.0,
                "free_cash_usd": 0.0,
                "swept_treasury_usd": 0.0,
                "last_tick_ms": t0,
                "ewma_24h_apr_by_symbol": {"HYPE": {"val": 28.0, "last_ms": t0, "samples": 24}},
                "positions": {
                    "HYPE": {
                        "base_symbol": "HYPE",
                        "spot_pair": "@107",
                        "spot_token": "HYPE",
                        "asset_tier": "Crypto - Large Cap",
                        "direction": "forward",
                        "qty": 500.0,
                        "entry_spot_px": 20.0,
                        "entry_perp_px": 20.0,
                        "last_spot_px": 10.0,
                        "last_perp_px": 10.0,
                        "spot_notional_usd": 5_000.0,
                        "spot_collateral_usd": 5_000.0,
                        "perp_notional_usd": 5_000.0,
                        "perp_margin_usd": 2_500.0,  # right at target_margin (no excess to repay!)
                        "khype_collateral_loop": True,
                        "khype_borrowed_margin_usd": 4_200.0,  # LTV = 4200/5000 = 0.84 >= 0.80!
                        "max_leverage": 10,
                        "hours_held": 24.0,
                        "opened_ms": t0 - 24 * 3_600_000,
                        "last_accrual_ms": t0,
                        "entry_cost_usd": 5.5,
                        "cum_cost_usd": 5.5,
                        "cum_funding_usd": 10.0,
                        "cum_basis_mtm_usd": 0.0,
                        "payback_achieved": True,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    r_liq = spa.run_spot_perp_paper_tick(
        state_dir=sp_liq_dir,
        data_root=tmp_path,
        cfg=cfg,
        now_ms=t1,
        markets=_mk_hype_mkt(10.0),
        book_fetcher=books_10,
        hlp_summary=(11.90, 150_000_000.0),
    )
    assert "HYPE" not in r_liq["state"]["positions"]
    close_tr = [tr for tr in r_liq["trades_this_tick"] if tr["action"] == "CLOSE"]
    assert close_tr and close_tr[0]["reason"] == "khype_cdp_ltv_liquidation_guard"
    assert close_tr[0]["execution_mode"] == "TAKER"


def test_h3_maker_first_legging_preserves_hedge_l2_slip_and_charges_taker_fee(tmp_path: Path) -> None:
    """H3: Maker-First Legging NEVER zeroes market-hedged L2 slip, charges taker fee on hedged leg,
    skips passive ALO check on hedged leg, and ranks Cross-DEX Option A vs B by total one-way cost."""
    t0 = _ts_h(0)

    # 1) CEXxDEX: Thin HL book + deep OKX book with razor-thin 0.1 bps spread (would fail CEX ALO safety if checked!),
    #    use_maker_fees=True + enable_maker_first_legging=True -> passive HL + OKX market hedge!
    def _book_thin_hl(venue: str, _sym: str, _coin: str = ""):
        if venue == "hyperliquid":
            return [(99.99, 10.0), (99.80, 500.0)], [(100.01, 10.0), (100.20, 500.0)]
        # OKX: 1.5 bps half-spread ($100.015 ask vs $100.00 mid) so cex_slip == 1.5 bps!
        return [(99.985, 500.0)], [(100.015, 500.0)]

    r_cx = cxd.run_cex_dex_paper_tick(
        None,
        state_dir=tmp_path / "cx_h3",
        cfg=cxd.CexDexPaperConfig(
            slot_notional_usd=8_000.0,
            child_clip_usd=2_000.0,
            use_hl_maker_fee=True,
            use_maker_fees=True,  # even with use_maker_fees=True, maker-first MUST charge cex_taker_fee_bps!
            hl_maker_fee_bps=1.5,
            cex_maker_fee_bps=1.5,
            cex_taker_fee_bps=5.0,
            rebalance_drag_bps=0.5,
            maker_subslot_lvr_bps=0.5,
            use_passive_alo=True,
            enable_maker_first_legging=True,
            max_l2_slip_bps=4.0,
            max_payback_hours=48.0,
            min_persistence_ticks=1,
            use_ewma_entry_gate=False,
            enforce_cex_settlement_clock=False,
        ),
        now_ms=t0,
        hl_quotes={"ARB": _q("hyperliquid", "ARB", 100.0, 95.0)},
        cex_quotes_by_venue={"okx": {"ARB": _q("okx", "ARB", 100.0, 0.0, raw_sym="ARB-USDT-SWAP")}},
        book_fetcher=_book_thin_hl,
    )
    assert "ARB" in r_cx["state"]["positions"]
    p_cx = r_cx["state"]["positions"]["ARB"]
    assert p_cx["maker_first_leg"] == "hyperliquid"
    assert p_cx["entry_cex_limit_px"] is None  # CEX passive ALO check skipped on market-hedged leg
    assert p_cx["entry_exec_slip_bps"] == pytest.approx(1.5, abs=0.05)  # NEVER zeroed!
    assert p_cx["entry_one_way_fee_bps"] == pytest.approx(7.5, abs=1e-4)  # 1.5 + 0.5 + 5.0 (taker) + 0.5
    assert p_cx["cum_cost_usd"] == pytest.approx(2_000.0 * (7.5 + 1.5) / 1e4, abs=0.05)

    # 2) Cross-DEX Option A vs Option B:
    #    (a) Thin Lighter book + deep HL book -> Option A (Lighter passive + HL TAKER 4.5 bps hedge)!
    def _book_thin_lt(venue: str, _sym: str, _coin: str = ""):
        if venue == "hyperliquid":
            return [(99.985, 500.0)], [(100.015, 500.0)]  # 1.5 bps half-spread -> hl_slip = 1.5 bps
        return [(99.99, 5.0), (99.50, 500.0)], [(100.01, 5.0), (100.50, 500.0)]  # $500 at BBO -> thin!

    r_cd_a = cdx.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=tmp_path / "cd_h3_a",
        cfg=cdx.CrossDexPaperConfig(
            slot_notional_usd=5_000.0,
            child_clip_usd=2_000.0,
            use_hl_maker_fee=True,
            use_passive_alo=True,
            use_other_maker_alo=True,
            enable_maker_first_legging=True,
            hl_fee_bps=4.5,
            hl_maker_fee_bps=1.5,
            lighter_fee_bps=0.0,
            maker_subslot_lvr_bps=0.5,
            max_l2_slip_bps=5.0,
            min_persistence_ticks=1,
            use_ewma_entry_gate=False,
        ),
        now_ms=t0,
        hl_quotes={"ARB": _q("hyperliquid", "ARB", 100.0, 95.0)},
        lighter_quotes={"ARB": _q("lighter", "ARB", 100.0, 0.0)},
        extended_quotes={},
        book_fetcher=_book_thin_lt,
    )
    assert "ARB" in r_cd_a["state"]["positions"]
    p_a = r_cd_a["state"]["positions"]["ARB"]
    assert p_a["maker_first_leg"] == "lighter"
    assert p_a["entry_hl_limit_px"] is None  # HL passive ALO skipped since HL is market-hedged
    assert p_a["entry_exec_slip_bps"] == pytest.approx(1.5, abs=0.05)  # HL market hedge slip preserved!
    assert p_a["entry_one_way_fee_bps"] == pytest.approx(5.0, abs=1e-4)  # HL taker 4.5 + Lighter 0.0 + LVR 0.5!

    #    (b) Thin HL book + deep Lighter book -> Option B (HL passive + Lighter 0 bps hedge): 6.5 bps RT!
    r_cd_b = cdx.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=tmp_path / "cd_h3_b",
        cfg=cdx.CrossDexPaperConfig(
            slot_notional_usd=5_000.0,
            child_clip_usd=2_000.0,
            use_hl_maker_fee=True,
            use_passive_alo=True,
            use_other_maker_alo=True,
            enable_maker_first_legging=True,
            hl_fee_bps=4.5,
            hl_maker_fee_bps=1.5,
            lighter_fee_bps=0.0,
            maker_subslot_lvr_bps=0.5,
            max_l2_slip_bps=5.0,
            min_persistence_ticks=1,
            use_ewma_entry_gate=False,
        ),
        now_ms=t0,
        hl_quotes={"ARB": _q("hyperliquid", "ARB", 100.0, 80.0)},
        lighter_quotes={"ARB": _q("lighter", "ARB", 100.0, 0.0)},
        extended_quotes={},
        book_fetcher=_book_thin_hl,
    )
    assert "ARB" in r_cd_b["state"]["positions"]
    p_b = r_cd_b["state"]["positions"]["ARB"]
    assert p_b["maker_first_leg"] == "hyperliquid"
    assert p_b["entry_other_limit_px"] is None  # Lighter passive ALO skipped since Lighter is market-hedged
    assert p_b["entry_exec_slip_bps"] == pytest.approx(1.5, abs=0.05)
    assert p_b["entry_one_way_fee_bps"] == pytest.approx(2.0, abs=1e-4)  # HL maker 1.5 + LVR 0.5 + Lighter 0.0


def test_h4_m7_l6_cex_dex_squeeze_guard_switch_none_apr_prevalidation_and_neg_cash(tmp_path: Path) -> None:
    """H4/M7/L6: Squeeze funding-interval guard fires on 8h mismatch, opportunity switch works with
    idle_cash_lending_apr_pct=None & pre-validates venue cap before closing worst_coin, and L6 preserves negative free cash."""
    t0 = _ts_h(0)
    deep = lambda *_a, **_kw: ([(99.995, 5_000.0)], [(100.005, 5_000.0)])

    # H4a: Squeeze funding (-250% <= -200%) with 8h OKX contract MUST be blocked by funding_interval_mismatch_squeeze!
    r_sq = cxd.run_cex_dex_paper_tick(
        None,
        state_dir=tmp_path / "cx_sq",
        cfg=cxd.CexDexPaperConfig(
            require_funding_interval_match_on_squeeze=True,
            squeeze_funding_apr_threshold=-200.0,
            min_persistence_ticks=1,
            use_ewma_entry_gate=False,
            enforce_cex_settlement_clock=False,
            max_payback_hours=60.0,
        ),
        now_ms=t0,
        hl_quotes={"BERA": _q("hyperliquid", "BERA", 100.0, -250.0)},
        cex_quotes_by_venue={"okx": {"BERA": _q("okx", "BERA", 100.0, 0.0, raw_sym="BERA-USDT-SWAP")}},
        book_fetcher=deep,
    )
    assert "BERA" not in r_sq["state"]["positions"]
    assert any(
        "funding_interval_mismatch_squeeze" in str(rej.get("detail", ""))
        for rej in r_sq["state"]["recent_gate_rejections"]
    )

    # H4b + M7: Opportunity switch with idle_cash_lending_apr_pct=None & infeasible venue cap MUST NOT crash
    # AND MUST NOT close worst_coin ("OLD") when target venue ("bybit") is already at 25% cap!
    sw_dir = tmp_path / "cx_sw"
    sw_dir.mkdir(parents=True, exist_ok=True)
    _write_live_tier0(tmp_path, tier0_apr_pct=11.24)
    # Seed 2 slots (max_slots=2): OLD on okx (paid back, 25% APR), CAP on bybit ($24,000 margin = 24% of $100k eq -> bybit full!)
    (sw_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 100_000.0,
                "free_cash_usd": 44_000.0,
                "swept_treasury_usd": 0.0,
                "last_tick_ms": t0,
                "last_idle_accrual_ms": t0,
                "positions": {
                    "OLD": {
                        "coin": "OLD",
                        "cex_venue": "okx",
                        "cex_raw_symbol": "OLD-USDT-SWAP",
                        "hl_sign": -1.0,
                        "leg_notional_usd": 8_000.0,
                        "hl_notional_usd": 8_000.0,
                        "cex_notional_usd": 8_000.0,
                        "hl_margin_usd": 4_000.0,
                        "cex_margin_usd": 4_000.0,
                        "margin_locked_usd": 8_000.0,
                        "last_hl_px": 100.0,
                        "last_cex_px": 100.0,
                        "entry_spread_apr_pct": 25.0,
                        "live_spread_apr_pct": 25.0,
                        "opened_ms": t0 - 48 * 3_600_000,
                        "last_accrual_ms": t0,
                        "cum_funding_usd": 60.0,
                        "cum_cost_usd": 6.0,
                        "payback_achieved": True,
                    },
                    "CAP": {
                        "coin": "CAP",
                        "cex_venue": "bybit",
                        "cex_raw_symbol": "CAPUSDT",
                        "hl_sign": -1.0,
                        "leg_notional_usd": 48_000.0,
                        "hl_notional_usd": 48_000.0,
                        "cex_notional_usd": 48_000.0,
                        "hl_margin_usd": 24_000.0,
                        "cex_margin_usd": 24_000.0,
                        "margin_locked_usd": 48_000.0,
                        "last_hl_px": 100.0,
                        "last_cex_px": 100.0,
                        "entry_spread_apr_pct": 60.0,
                        "live_spread_apr_pct": 60.0,
                        "opened_ms": t0 - 48 * 3_600_000,
                        "last_accrual_ms": t0,
                        "payback_achieved": False,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    r_sw = cxd.run_cex_dex_paper_tick(
        None,
        state_dir=sw_dir,
        cfg=cxd.CexDexPaperConfig(
            max_slots=2,
            slot_notional_usd=8_000.0,
            per_leg_leverage=2.0,
            max_single_cex_venue_share=0.25,
            idle_cash_lending_apr_pct=None,  # H4b: MUST NOT raise TypeError!
            switch_uplift_apr_pct=25.0,
            switch_max_payback_hours=24.0,
            max_payback_hours=48.0,
            min_persistence_ticks=1,
            use_ewma_entry_gate=False,
            enforce_cex_settlement_clock=False,
        ),
        now_ms=t0 + 3_600_000,
        hl_quotes={
            "OLD": _q("hyperliquid", "OLD", 100.0, 25.0),
            "CAP": _q("hyperliquid", "CAP", 100.0, 60.0),
            "NEW": _q("hyperliquid", "NEW", 100.0, 150.0),
        },
        cex_quotes_by_venue={
            "okx": {"OLD": _q("okx", "OLD", 100.0, 0.0, raw_sym="OLD-USDT-SWAP")},
            "bybit": {
                "CAP": _q("bybit", "CAP", 100.0, 0.0, raw_sym="CAPUSDT"),
                "NEW": _q("bybit", "NEW", 100.0, 0.0, raw_sym="NEWUSDT"),  # bybit already 24k + 4k = 28k > 25k cap!
            },
        },
        book_fetcher=deep,
    )
    # M7: Infeasible switch MUST keep OLD open and record switch_infeasible!
    assert "OLD" in r_sw["state"]["positions"]
    assert "NEW" not in r_sw["state"]["positions"]
    assert any(
        "switch_infeasible:bybit" in str(rej.get("detail", ""))
        for rej in r_sw["state"]["recent_gate_rejections"]
    )

    # L6: Severe drawdown state where prev_equity ($20k) < locked_start ($24k across 3 venues, <=20%/venue)
    # preserves -$4,000 negative free cash without fabricating cash, while clamping sweepable reserve to 0!
    dd_dir = tmp_path / "cx_dd"
    dd_dir.mkdir(parents=True, exist_ok=True)
    dd_positions = {
        coin_k: {
            "coin": coin_k,
            "cex_venue": ven_k,
            "cex_raw_symbol": raw_k,
            "hl_sign": -1.0,
            "leg_notional_usd": 8_000.0,
            "hl_notional_usd": 8_000.0,
            "cex_notional_usd": 8_000.0,
            "hl_margin_usd": 4_000.0,
            "cex_margin_usd": 4_000.0,
            "margin_locked_usd": 8_000.0,
            "last_hl_px": 100.0,
            "last_cex_px": 100.0,
            "entry_spread_apr_pct": 25.0,
            "live_spread_apr_pct": 25.0,
            "opened_ms": t0 - 24 * 3_600_000,
            "last_accrual_ms": t0,
            "payback_achieved": False,
        }
        for coin_k, ven_k, raw_k in (
            ("OLD1", "okx", "OLD1-USDT-SWAP"),
            ("OLD2", "bybit", "OLD2USDT"),
            ("OLD3", "binance", "OLD3USDT"),
        )
    }
    (dd_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 20_000.0,  # < locked_start ($24,000) => -$4,000 negative free cash!
                "free_cash_usd": -4_000.0,
                "swept_treasury_usd": 0.0,
                "last_tick_ms": t0,
                "last_idle_accrual_ms": t0,
                "positions": dd_positions,
            }
        ),
        encoding="utf-8",
    )
    r_dd = cxd.run_cex_dex_paper_tick(
        None,
        state_dir=dd_dir,
        cfg=cxd.CexDexPaperConfig(idle_cash_lending_apr_pct=11.24, max_tick_nav_jump_pct=0.0),
        now_ms=t0 + 3_600_000,
        hl_quotes={
            "OLD1": _q("hyperliquid", "OLD1", 100.0, 25.0),
            "OLD2": _q("hyperliquid", "OLD2", 100.0, 25.0),
            "OLD3": _q("hyperliquid", "OLD3", 100.0, 25.0),
        },
        cex_quotes_by_venue={
            "okx": {"OLD1": _q("okx", "OLD1", 100.0, 0.0, raw_sym="OLD1-USDT-SWAP")},
            "bybit": {"OLD2": _q("bybit", "OLD2", 100.0, 0.0, raw_sym="OLD2USDT")},
            "binance": {"OLD3": _q("binance", "OLD3", 100.0, 0.0, raw_sym="OLD3USDT")},
        },
        book_fetcher=deep,
        exit_only=True,
    )
    # All 3 stay open; equity MUST stay around $20,000 (not jump to $24,000 by clamping negative liquid cash to 0!)
    assert len(r_dd["state"]["positions"]) == 3
    assert r_dd["state"]["equity_usd"] == pytest.approx(20_000.0, abs=10.0)
    assert r_dd["state"]["swept_treasury_usd"] == pytest.approx(0.0)
    assert r_dd["state"]["tick_idle_yield_usd"] == pytest.approx(0.0)


def test_m4_boros_consistent_ref_source_post_pnl_free_collateral_cold_ewma_and_gate_interval(tmp_path: Path) -> None:
    """M4: Gate EWMA respects 4h/1h intervals, floating_reference_source predicate is consistent,
    cold EWMA guard blocks tick-1 spot fallback when configured, and free_collateral uses post-Step-1/2 equity."""
    # 1) Gate.io 4h interval (14,400s => 6 periods/day, NOT hardcoded 3/day!)
    base_ts = 1_770_000_000
    rows_4h = [{"t": base_ts + i * 14_400, "r": "0.0001"} for i in range(10)]  # 0.01% * 6 * 365 = 21.9% APR
    client_4h = httpx.Client(transport=httpx.MockTransport(lambda _req: httpx.Response(200, json=rows_4h)))
    try:
        ew72_4h, ew7d_4h, _ = boros.fetch_cex_funding_ewma_14d_apr_pct(client_4h, "gate", "BTC")
        assert ew72_4h == pytest.approx(21.9, abs=0.05)
        assert ew7d_4h is None  # 36h of history is not a 7d average
        # An explicit interval in the rows wins over the timestamps (3,600s => 24 periods/day => 87.6% APR)
        rows_4h[0]["funding_interval"] = 3_600
        ew72_1h, _, _ = boros.fetch_cex_funding_ewma_14d_apr_pct(client_4h, "gate", "BTC")
        assert ew72_1h == pytest.approx(87.6, abs=0.05)
    finally:
        client_4h.close()

    # 2) Cold-start EWMA guard (allow_spot_fallback_when_ewma_cold=False): blocks entry without EWMA snapshot
    _write_live_tier0(tmp_path, tier0_apr_pct=11.24)
    t0 = _ts_h(0)
    snap_cold = {
        "observed_at_ms": t0,
        "markets": [
            {
                "market_id": "hl-btc-cold",
                "name": "Hyperliquid BTC 25 Dec 2026",
                "symbol": "HYPERLIQUID-BTC-25DEC2026",
                "underlying": "BTC",
                "is_spread_market": False,
                "is_hyperliquid": True,
                "is_actionable": True,
                "days_to_maturity": 40.0,
                "floating_apr_pct": 10.0,
                "best_bid_apr_pct": 22.0,
                "best_ask_apr_pct": 22.5,
                "mark_apr_pct": 22.0,
                "collateral_symbol": "USDT0",
            }
        ],
    }
    r_cold = bp.run_boros_paper_tick(
        state_dir=tmp_path / "b_cold",
        cfg=bp.BorosPaperConfig(
            use_term_ewma_exit_reference=True,
            allow_spot_fallback_when_ewma_cold=False,
        ),
        now_ms=t0,
        snapshot=snap_cold,
        data_root=tmp_path,
    )
    assert r_cold["tick"]["opened_count"] == 0
    assert r_cold["state"]["boros_gate_rejections_detail"].get("ewma_warmup_pending", 0) == 1

    # 3) Consistent floating_reference_source="boros_api" predicate across eval, EWMA, and hourly accrual
    b_ref_dir = tmp_path / "b_ref"
    snap_ref0 = {
        "observed_at_ms": t0,
        "markets": [
            {
                "market_id": "sp-ref",
                "name": "Hyperliquid ETH - Gate ETHUSDT",
                "symbol": "HYPERLIQUID-ETH-GATE-ETHUSDT-25DEC2026",
                "underlying": "ETH",
                "is_spread_market": True,
                "is_hyperliquid": True,
                "is_actionable": True,
                "days_to_maturity": 45.0,
                "floating_reference_source": "boros_api",
                "floating_apr_pct": 12.0,
                "spread_floating_apr_pct": 99.0,  # MUST be ignored when floating_reference_source == "boros_api"!
                "ewma_72h_floating_apr_pct": 12.0,
                "best_bid_apr_pct": 22.0,
                "best_ask_apr_pct": 22.5,
                "mark_apr_pct": 22.0,
                "collateral_symbol": "USDT0",
            }
        ],
    }
    cfg_ref = bp.BorosPaperConfig(hold_to_maturity=True, use_term_ewma_exit_reference=True)
    r_ref0 = bp.run_boros_paper_tick(state_dir=b_ref_dir, cfg=cfg_ref, now_ms=t0, snapshot=snap_ref0, data_root=tmp_path)
    assert "sp-ref" in r_ref0["state"]["positions"]
    r_ref1 = bp.run_boros_paper_tick(
        state_dir=b_ref_dir,
        cfg=cfg_ref,
        now_ms=t0 + 3_600_000,
        snapshot={**snap_ref0, "observed_at_ms": t0 + 3_600_000},
        data_root=tmp_path,
    )
    assert r_ref1["state"]["positions"]["sp-ref"]["last_floating_apr_pct"] == pytest.approx(12.0)

    # 4) Step 3 free_collateral uses post-Step-1/2 equity (reserve yield + funding unlocks collateral for a new slot!)
    b_fc_dir = tmp_path / "b_fc"
    b_fc_dir.mkdir(parents=True, exist_ok=True)
    # Starting equity $1,248 < req_collateral $1,250 ($5k * 0.25), but 24h Tier-0 yield @ 100% APR adds +$3.42 -> $1,251.42 >= $1,250!
    (b_fc_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 1_248.0,
                "equity_usd": 1_248.0,
                "last_tick_ms": t0,
                "last_idle_accrual_ms": t0,
                "positions": {},
            }
        ),
        encoding="utf-8",
    )
    r_fc = bp.run_boros_paper_tick(
        state_dir=b_fc_dir,
        cfg=bp.BorosPaperConfig(
            starting_capital_usd=1_248.0,
            slot_notional_usd=5_000.0,
            collateral_margin_ratio=0.25,
            enable_idle_cash_sweep=True,
            idle_cash_lending_apr_pct=100.0,  # +$3.42 in 24h pushes post-Step-1 equity above $1,250!
            max_tick_nav_jump_pct=0.0,
            use_term_ewma_exit_reference=True,
        ),
        now_ms=t0 + 24 * 3_600_000,
        snapshot={
            "observed_at_ms": t0 + 24 * 3_600_000,
            "markets": [
                {
                    "market_id": "hl-sol-dec26",
                    "name": "Hyperliquid SOL 25 Dec 2026",
                    "symbol": "HYPERLIQUID-SOL-25DEC2026",
                    "underlying": "SOL",
                    "is_spread_market": False,
                    "is_hyperliquid": True,
                    "is_actionable": True,
                    "days_to_maturity": 40.0,
                    "floating_apr_pct": 10.0,
                    "ewma_72h_floating_apr_pct": 10.0,
                    "best_bid_apr_pct": 24.0,
                    "best_ask_apr_pct": 24.5,
                    "mark_apr_pct": 24.0,
                    "collateral_symbol": "USDT0",
                }
            ],
        },
        data_root=tmp_path,
    )
    assert r_fc["tick"]["opened_count"] == 1
    assert "hl-sol-dec26" in r_fc["state"]["positions"]


def test_m9_payback_autopilot_and_churn_detectors_credit_swept_tier0_carry(tmp_path: Path) -> None:
    """M9: build_payback_payload credits swept Tier-0 carry in BOTH Autopilot sleeve_by_name AND churn_detectors."""
    overview = {
        "cross_dex_paper": {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 50_015.40,
            "swept_treasury_usd": 50_015.40,
            "reserve_apr_pct": 11.24,
            "cum_idle_yield_usd": 15.40,
            "cum_funding_usd": 0.0,
            "cum_costs_usd": 0.0,
            "positions": {},
        },
        "hip3_paper": {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 50_015.40,
            "swept_treasury_usd": 50_015.40,
            "reserve_apr_pct": 11.24,
            "cum_idle_yield_usd": 15.40,
            "cum_funding_usd": 0.0,
            "cum_costs_usd": 0.0,
            "positions": {},
        },
        "cex_dex_paper": {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_030.79,
            "swept_treasury_usd": 100_030.79,
            "reserve_apr_pct": 11.24,
            "cum_idle_yield_usd": 30.79,
            "cum_funding_usd": 0.0,
            "cum_costs_usd": 0.0,
            "positions": {},
        },
        "autopilot": {
            "starting_capital_usd": 200_000.0,
            "net_equity_usd": 200_061.59,
            "equity_usd": 200_061.59,
            "sleeves": [
                {"name": "cross_dex_paper", "allocation_usd": 50_000.0, "actual_weight_pct": 25.0},
                {"name": "hip3_paper", "allocation_usd": 50_000.0, "actual_weight_pct": 25.0},
                {"name": "cex_dex_paper", "allocation_usd": 100_000.0, "actual_weight_pct": 50.0},
            ],
        },
    }
    payload = pb.build_payback_payload(
        tmp_path,
        overview=overview,
        now_utc=datetime(2026, 12, 8, 15, 0, tzinfo=timezone.utc),
    )
    by_sid = {s["strategy_id"]: s for s in payload["strategies"]}
    ap_row = by_sid["autopilot"]
    assert ap_row["reserve_notional_usd"] > 199_000.0
    assert ap_row["gross_carry_per_day_usd"] > 60.0
    assert ap_row["earned_carry_usd"] > 50.0

    churn_by_sid = {c["strategy_id"]: c for c in payload["churn_detectors"]}
    for sid in ("cross_dex_paper", "hip3_paper", "cex_dex_paper"):
        assert churn_by_sid[sid]["daily_carry_usd"] > 14.0, sid
        assert churn_by_sid[sid]["verdict"] == "healthy_carry", sid


def test_codex_p2_cross_dex_switch_compares_dollar_carry_for_smaller_child_clip(tmp_path: Path) -> None:
    """Codex P2: Cross-DEX opportunity switch must compare annual dollar carry (incl. freed margin @ Tier-0)
    and dollar switch costs, so a $1,750 child clip cannot evict a larger $5,000 paid-back slot with higher dollar carry."""
    t0 = _ts_h(0)
    tight = lambda *_a, **_kw: ([(99.995, 5_000.0)], [(100.005, 5_000.0)])

    def _seed_5k_sol(state_dir: Path) -> None:
        state_dir.mkdir(parents=True, exist_ok=True)
        (state_dir / "state.json").write_text(
            json.dumps(
                {
                    "starting_capital_usd": 50_000.0,
                    "equity_usd": 50_050.0,
                    "free_cash_usd": 45_050.0,
                    "swept_treasury_usd": 0.0,
                    "last_tick_ms": t0 - 3_600_000,
                    "last_idle_accrual_ms": t0 - 3_600_000,
                    "positions": {
                        "SOL": {
                            "coin": "SOL",
                            "raw_hl_symbol": "SOL",
                            "other_dex": "lighter",
                            "entry_type": "carry_persistent",
                            "direction": "Short HL / Long Lighter",
                            "hl_sign": -1.0,
                            "leg_notional_usd": 5_000.0,
                            "hl_qty": 50.0,
                            "other_qty": 50.0,
                            "hl_notional_usd": 5_000.0,
                            "other_notional_usd": 5_000.0,
                            "per_leg_leverage": 2.0,
                            "margin_locked_usd": 5_000.0,
                            "opened_ms": t0 - 48 * 3_600_000,
                            "last_accrual_ms": t0 - 3_600_000,
                            "hours_held": 48.0,
                            "entry_hl_px": 100.0,
                            "entry_other_px": 100.0,
                            "last_hl_px": 100.0,
                            "last_other_px": 100.0,
                            "entry_spread_apr_pct": 40.0,
                            "live_spread_apr_pct": 40.0,
                            "ewma_spread_apr_pct": 40.0,
                            "entry_cost_usd": 1.0,
                            "cum_cost_usd": 1.0,
                            "cum_funding_usd": 50.0,
                            "cum_hl_funding_usd": 50.0,
                            "cum_other_funding_usd": 0.0,
                            "cum_basis_mtm_usd": 0.0,
                            "payback_achieved": True,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )

    base_cfg = cdx.CrossDexPaperConfig(
        max_slots=1,
        slot_notional_usd=5_000.0,
        child_clip_usd=1_750.0,
        per_leg_leverage=2.0,
        idle_cash_lending_apr_pct=10.42,
        funding_mean_reversion_discount=0.0,
        entry_apr_pct=20.0,
        switch_uplift_apr_pct=25.0,
        switch_max_payback_hours=24.0,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        require_7d_hl_funding_stability=False,
        min_half_life_to_breakeven_ratio=0.0,
        max_breakeven_hours=200.0,
    )

    # Case A: ARB@lighter at 80% APR (+40% APR uplift > 25%) on $1,750 clip earns $1,750*80% + $3,250*10.42% = $1,738.65/yr
    # which is LESS than existing $5,000 SOL @ 40% = $2,000/yr -> switch MUST BE REJECTED!
    dir_reject = tmp_path / "cdx_sw_reject"
    _seed_5k_sol(dir_reject)
    r_rej = cdx.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=dir_reject,
        cfg=base_cfg,
        now_ms=t0,
        hl_quotes={"SOL": _q("hyperliquid", "SOL", 100.0, 40.0), "ARB": _q("hyperliquid", "ARB", 100.0, 80.0)},
        lighter_quotes={"SOL": _q("lighter", "SOL", 100.0, 0.0), "ARB": _q("lighter", "ARB", 100.0, 0.0)},
        extended_quotes={},
        book_fetcher=tight,
    )
    assert list(r_rej["state"]["positions"].keys()) == ["SOL"]
    assert "ARB" not in r_rej["state"]["positions"]

    # Case B: ARB@lighter at 200% APR on $1,750 clip earns $1,750*200% + $3,250*10.42% = $3,838.65/yr > $2,000/yr
    # with dollar switch payback well under 24h -> switch MUST EXECUTE cleanly!
    dir_accept = tmp_path / "cdx_sw_accept"
    _seed_5k_sol(dir_accept)
    r_acc = cdx.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=dir_accept,
        cfg=base_cfg,
        now_ms=t0,
        hl_quotes={"SOL": _q("hyperliquid", "SOL", 100.0, 40.0), "ARB": _q("hyperliquid", "ARB", 100.0, 200.0)},
        lighter_quotes={"SOL": _q("lighter", "SOL", 100.0, 0.0), "ARB": _q("lighter", "ARB", 100.0, 0.0)},
        extended_quotes={},
        book_fetcher=tight,
    )
    assert list(r_acc["state"]["positions"].keys()) == ["ARB"]
    assert r_acc["state"]["positions"]["ARB"]["leg_notional_usd"] == pytest.approx(1_750.0)
    assert any(
        t.get("action") == "CLOSE" and t.get("coin") == "SOL" and "opportunity_switch(" in str(t.get("reason"))
        for t in r_acc["trades"]
    )

