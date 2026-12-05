"""Wave-4 PR 4 regression suite: MM v4, T-KAN v4, Doctor Check #6, Boros fixes, Micro-Alpha v2, Testnet ALO."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_autopilot as ap
from hl_quant import hl_boros_fixed_funding as bff
from hl_quant import hl_boros_paper as bp
from hl_quant import hl_diagnostics_doctor as doc
from hl_quant import hl_lob_tkan as tkan
from hl_quant import hl_micro_alpha_paper as ma
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_onchain_event_alpha as onchain
from hl_quant import hl_telemetry_diagnostics as td
from hl_quant import hl_testnet_executor as ex
from hl_quant.scheduler import build_job_specs


# ---------------------------------------------------------------------------
# Batch A: MM v4, T-KAN v4, Doctor Check #6, Autopilot MM scoping
# ---------------------------------------------------------------------------


def test_mm_v4_dvol_tradfi_decoupling_and_exact_deployer_fee_scale() -> None:
    """BTC DVOL only halts/widens crypto & crypto-proxy assets; TradFi equities/metals/FX stay active; exact deployerFeeScale applies."""
    assert mm.is_crypto_dvol_sensitive_coin("BTC") is True
    assert mm.is_crypto_dvol_sensitive_coin("HYPE") is True
    assert mm.is_crypto_dvol_sensitive_coin("xyz:MSTR") is True
    assert mm.is_crypto_dvol_sensitive_coin("xyz:COIN") is True
    assert mm.is_crypto_dvol_sensitive_coin("xyz:NVDA") is False
    assert mm.is_crypto_dvol_sensitive_coin("xyz:SILVER") is False
    assert mm.is_crypto_dvol_sensitive_coin("xyz:EUR") is False
    assert mm.is_crypto_dvol_sensitive_coin("xyz:SP500") is False

    # DVOL=85 halts BTC and xyz:MSTR, but does NOT halt or widen xyz:NVDA
    halt_m, sp_m, inv_m, reason_m = mm.evaluate_dvol_mm_guard(85.0, 1.3, coin="xyz:MSTR")
    halt_n, sp_n, inv_n, reason_n = mm.evaluate_dvol_mm_guard(85.0, 1.3, coin="xyz:NVDA")
    assert halt_m is True and reason_m is not None
    assert halt_n is False and reason_n is None
    assert sp_n == pytest.approx(1.0)
    assert inv_n == pytest.approx(1.0)

    # Exact per-asset deployerFeeScale maker fee:
    # growth_mode=True, scale=1.0 -> 0.30 bps; growth_mode=True, scale=0.0 -> 0.15 bps; growth_mode=True, scale=0.5 -> 0.225 bps
    p_base = mm.ASParams(hip3_growth_mode=True)
    assert p_base.effective_maker_fee_bps() == pytest.approx(0.30)
    p_scale0 = mm.ASParams(hip3_growth_mode=True, deployer_fee_scale=0.0)
    assert p_scale0.effective_maker_fee_bps() == pytest.approx(0.15)
    p_scale05 = mm.ASParams(hip3_growth_mode=True, deployer_fee_scale=0.5)
    assert p_scale05.effective_maker_fee_bps() == pytest.approx(0.225)
    p_non_gm = mm.ASParams(hip3_growth_mode=False, deployer_fee_scale=0.5)
    assert p_non_gm.effective_maker_fee_bps() == pytest.approx(1.5)


def test_mm_v4_depth_toxicity_net_of_d_and_h6_veto_and_short_only_equity_skew(tmp_path: Path) -> None:
    """depth_toxicity_bps subtracts d (preserving implied_min_half_spread == adv+fee); H6 blocks toxic side; HIP-3 equity skew is SHORT+-only."""
    ts0 = 1_796_000_000_000
    rows = []
    rng = np.random.default_rng(11)
    px = 100.0
    for i in range(320):
        px = px * (1.0 + float(rng.normal(0.0, 0.0008)))
        rows.append(
            {
                "book_time_ms": ts0 + i * 1_000,
                "coin": "xyz:NVDA",
                "best_bid": px - 0.01,
                "best_ask": px + 0.01,
                "mid_px": px,
                "bid_sz1": 100.0,
                "ask_sz1": 100.0,
            }
        )
    cal = mm.calibrate_as_arrival_intensity(
        pd.DataFrame(rows), maker_fee_bps=0.30, horizon_sec=5.0, adverse_horizon_sec=5.0
    )
    assert cal.implied_min_half_spread_bps == pytest.approx(round(float(cal.adverse_term_bps) + 0.30, 2))
    dt_map = cal.toxicity_by_depth_bps
    assert dt_map and all(float(v) >= 0.0 for v in dt_map.values())
    assert float(dt_map["8"]) <= float(dt_map["3"]) + 1e-6

    # 2. H6 stress loader + one-sided toxic veto in compute_as_quotes
    ev_dir = tmp_path / "hl_onchain_events"
    ev_dir.mkdir(parents=True, exist_ok=True)
    (ev_dir / "latest_snapshot.json").write_text(
        json.dumps(
            {
                "observed_at_ms": ts0,
                "h6_events": [
                    {"coin": "SOL", "mark_vs_oracle_bps": -90.0, "mid_vs_mark_bps": 0.0},
                    {"coin": "ETH", "mark_vs_oracle_bps": 95.0, "mid_vs_mark_bps": 0.0},
                ],
            }
        ),
        encoding="utf-8",
    )
    biases = onchain.load_h6_mark_oracle_biases(tmp_path, now_ms=ts0 + 60_000)
    assert biases["SOL"] == pytest.approx(-1.0)
    assert biases["ETH"] == pytest.approx(1.0)

    book_sol = mm.L2BookSnapshot("SOL", ts0, 99.95, 100.05, 100.0, 100.0, 0.0, 100.0, 100.0, 10.0)
    spec_sol = mm.AssetSpec("SOL", sz_decimals=2, max_leverage=10)
    p = mm.ASParams(min_book_spread_bps=0.0, require_book_half_spread_ge_calibrated=False, clamp_to_bbo=False)
    q_neg = mm.compute_as_quotes(book_sol, spec_sol, inventory_sz=0.0, sigma_tau_bps=3.0, params=p, h6_stress_bias=-1.0)
    assert q_neg.bid_px is None and q_neg.ask_px is not None
    q_pos = mm.compute_as_quotes(book_sol, spec_sol, inventory_sz=0.0, sigma_tau_bps=3.0, params=p, h6_stress_bias=1.0)
    assert q_pos.ask_px is None and q_pos.bid_px is not None

    # 3. HIP-3 US equity funding-skew is SHORT+-only (negative funding does NOT shift inventory long!)
    book_nvda = mm.L2BookSnapshot("xyz:NVDA", ts0, 99.95, 100.05, 100.0, 100.0, 0.0, 100.0, 100.0, 10.0)
    spec_nvda = mm.AssetSpec("xyz:NVDA", sz_decimals=2, max_leverage=10, growth_mode=True)
    p_eq = mm.ASParams.mm_v31_hip3_growth(
        require_book_half_spread_ge_calibrated=False,
        clamp_to_bbo=False,
        funding_target_inventory_share=0.35,
        funding_target_inventory_min_apr_pct=30.0,
    )
    q_zero = mm.compute_as_quotes(book_nvda, spec_nvda, inventory_sz=0.0, sigma_tau_bps=3.0, params=p_eq, funding_rate_1h_bps=0.0)
    q_neg_f = mm.compute_as_quotes(book_nvda, spec_nvda, inventory_sz=0.0, sigma_tau_bps=3.0, params=p_eq, funding_rate_1h_bps=-0.70)
    assert q_neg_f.reservation_px == pytest.approx(q_zero.reservation_px)
    q_pos_f = mm.compute_as_quotes(book_nvda, spec_nvda, inventory_sz=0.0, sigma_tau_bps=3.0, params=p_eq, funding_rate_1h_bps=0.70)
    assert q_pos_f.reservation_px < q_zero.reservation_px


def test_mm_v4_tkan_v4_defaults_decimation_and_from_dict_upgrade() -> None:
    """T-KAN v4 defaults (5 knots, lags=(0,2), ridge=35, cap=5 bps), 5s non-overlapping decimation, and monitor from_dict auto-upgrade."""
    fc = tkan.TemporalKANSplineForecaster()
    assert fc.n_knots == 5
    assert fc.lags == (0, 2)
    assert fc.ridge_alpha == pytest.approx(35.0)
    assert fc.max_pred_bps == pytest.approx(5.0)

    legacy_mon = tkan.RollingAlphaDecayMonitor.from_dict(
        {
            "window_size": 50,
            "min_samples": 15,
            "full_ic_threshold": 0.10,
            "zero_ic_threshold": 0.03,
            "cold_start_scale": 0.5,
            "pairs": [[1.0, 1.0], [2.0, 2.0]],
        }
    )
    assert legacy_mon.zero_ic_threshold == pytest.approx(0.05)
    assert legacy_mon.full_ic_threshold == pytest.approx(0.15)
    assert legacy_mon.cold_start_scale == pytest.approx(0.0)

    rng = np.random.default_rng(42)
    df = pd.DataFrame(rng.normal(0.0, 1.0, size=(40, 4)), columns=list(tkan.DEFAULT_LOB_FEATURES))
    X, names = fc.build_lagged_matrix(df)
    fc.fit(X, rng.normal(0.0, 1.0, size=len(X)), feature_names=names)
    eng = tkan.OnlineTKANEngine(forecaster=fc, horizon_ms=5_000, decimate_monitor_updates=True)
    ts0 = 1_796_000_000_000
    for i in range(20):
        px = 100.0 + 0.01 * i
        snap = mm.L2BookSnapshot("xyz:NVDA", ts0 + i * 1_000, px - 0.02, px + 0.02, 50.0, 40.0, 0.1, px, px, 4.0)
        eng.on_tick(snap, ts_ms=ts0 + i * 1_000, mid_px=px)
    assert 2 <= len(eng.monitor._pairs) <= 4


def test_mm_v4_doctor_check6_active_venue_no_nonebps_and_autopilot_active_universe_markout(tmp_path: Path) -> None:
    """Doctor Check #6 selects active HIP-3 venue, formats N/A (never Nonebps), scopes tkan_health, and Autopilot scopes MM markout."""
    now_ms = 1_796_400_000_000
    mm_dir = tmp_path / "hl_mm_paper_queue"
    mm_dir.mkdir(parents=True, exist_ok=True)
    (mm_dir / "summary.json").write_text(
        json.dumps(
            {
                "updated_at_ms": now_ms - 30_000,
                "active_universe": ["xyz:NVDA"],
                "starting_capital_usd": 10_000.0,
                "equity_usd": 10_000.0,
                "total_fills": 25,
                "summaries": {
                    "xyz:NVDA": {
                        "observed_at_ms": now_ms - 30_000,
                        "maker_fee_bps": 0.30,
                        "fills": 15,
                        "fills_count": 15,
                        "avg_markout_5s_bps": 1.2,
                        "mean_markout_5s_bps": 1.2,
                        "realized_pnl_usd": 12.0,
                        "inventory_sz": 0.0,
                        "halt_reason": "us_open_equity_pause",
                        "tkan_enabled": True,
                        "tkan_alpha_ic": 0.18,
                        "tkan_confidence_scale": 1.0,
                        "tkan_decayed": False,
                        "tkan_n_obs": 30,
                    },
                    "xyz:OLD": {
                        "observed_at_ms": now_ms - 86_400_000,
                        "maker_fee_bps": 0.30,
                        "fills": 10,
                        "fills_count": 10,
                        "avg_markout_5s_bps": -9.5,
                        "mean_markout_5s_bps": -9.5,
                        "realized_pnl_usd": -80.0,
                        "inventory_sz": 0.0,
                        "halt_reason": "book_spread_below_min",
                        "tkan_enabled": True,
                        "tkan_alpha_ic": -0.25,
                        "tkan_confidence_scale": 0.0,
                        "tkan_decayed": True,
                        "tkan_n_obs": 50,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    mm_diag = doc.build_mm_diagnostics_payload(tmp_path)
    # Retired xyz:OLD (-0.25 IC, decayed=True) must be excluded from tkan_health -> active xyz:NVDA only (+0.18)
    assert "xyz:NVDA" in mm_diag["tkan_health"]["ic_by_coin"]
    assert "xyz:OLD" not in mm_diag["tkan_health"]["ic_by_coin"]
    assert mm_diag["tkan_health"]["rolling_ic_5s"] == pytest.approx(0.18, abs=0.01)
    vfv = mm_diag["venue_fee_viability"]["hip3_growth"]
    assert vfv["universe_coins_count"] == 1
    assert vfv["active_coins_count"] == 0
    assert mm_diag["dominant_pause_reason"] == "us_open_equity_pause"

    # Doctor Check #6 (MM_UNIVERSE_STARVATION) must NOT print "Nonebps" and must surface dominant pause reason
    doctor_payload = doc.build_doctor_diagnostics_payload(tmp_path)
    mm_findings = [f for f in doctor_payload["checks"] if f.get("check_id") == "MM_UNIVERSE_STARVATION"]
    assert len(mm_findings) == 1
    f6 = mm_findings[0]
    assert "Nonebps" not in f6["summary"]
    assert "Nonebps" not in f6["hint"]
    assert "us_open_equity_pause" in f6["summary"]
    assert f6["evidence"]["dominant_pause_reason"] == "us_open_equity_pause"

    # Autopilot MM sleeve aggregates ONLY active universe xyz:NVDA (+1.2 bps markout, 15 fills), ignoring retired xyz:OLD (-9.5 bps)
    desk_snaps = ap.collect_desk_sleeve_metrics(tmp_path)
    snap_ap = desk_snaps["mm_as_sleeve"]
    assert snap_ap["positions_count"] == 1
    assert snap_ap["fills_count"] == 15
    assert snap_ap["avg_markout_bps"] == pytest.approx(1.2)
    assert ap.AutopilotConfig().max_mm_sleeve_weight == pytest.approx(0.10)


# ---------------------------------------------------------------------------
# Batch B: Pendle Boros P0/P1 fixes
# ---------------------------------------------------------------------------


def test_boros_v4_normalized_ewma_amm_coarse_fallback_and_venue_expansion() -> None:
    """Normalized adjust=True EWMA removes t=0 over-weighting; AMM coarse fallback fills $25k; Lighter/Bybit/KuCoin classified."""
    # 1. Normalized adjust=True EWMA with huge outlier at t=0 followed by 48 steady observations at 10% APR
    rates = [500.0] + [10.0] * 48
    ew = bff.compute_funding_ewma_apr_pct(rates, tau_hours=168.0, step_hours=1.0)
    assert ew is not None
    # With unnormalized initial-value bias (~75% weight on t=0 at N=49, tau=168), ew would be >350%.
    # With normalized adjust=True weights, t=0 gets ~1.8% weight -> ew < 25%.
    assert ew < 25.0

    # 2. AMM coarse tickSize=0.001 fallback when tickSize=0.0001 runs out before $25k
    seen_ticks: list[str] = []

    def _ob_handler(req: httpx.Request) -> httpx.Response:
        tick = req.url.params.get("tickSize", "")
        seen_ticks.append(tick)
        if tick == "0.0001":
            # Only $5k depth on bid/ask (not enough for $25k)
            return httpx.Response(
                200,
                json={
                    "long": {"ia": [900], "sz": [str(int(5_000 * 1e18))]},
                    "short": {"ia": [1000], "sz": [str(int(5_000 * 1e18))]},
                },
            )
        # Coarse 0.001 provides deep $50k levels
        return httpx.Response(
            200,
            json={
                "long": {"ia": [85], "sz": [str(int(50_000 * 1e18))]},
                "short": {"ia": [105], "sz": [str(int(50_000 * 1e18))]},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_ob_handler)) as c:
        bid_vwap, ask_vwap, l2_half = bff.fetch_boros_orderbook_vwap(
            c, market_id=42, collateral_usd_px=1.0, target_notional_usd=25_000.0
        )
    assert seen_ticks == ["0.0001", "0.001"]
    assert bid_vwap is not None and ask_vwap is not None and l2_half is not None
    assert bid_vwap < ask_vwap

    # 3. Venue classification includes lighter, bybit, kucoin
    assert bff.classify_boros_market_venue(is_spread=False, is_hl=False, symbol="LIGHTER-BTC-USDT-26JUN") == "lighter"
    assert bff.classify_boros_market_venue(is_spread=False, is_hl=False, symbol="BYBIT-ETH-USDT-26JUN") == "bybit"
    assert bff.classify_boros_market_venue(is_spread=False, is_hl=False, symbol="KUCOIN-SOL-USDT-26JUN") == "kucoin"


def test_boros_v4_l2_vwap_entry_hardened_short_yu_dedup_and_telemetry(tmp_path: Path) -> None:
    """Boros paper: $25k L2 VWAP taker pricing, hardened 3-gate SHORT YU guard, USDT0 collateral dedup, basis_pnl_usd & entry_spread_apr_pct."""
    t0 = 1_796_000_000_000
    mat_ts = t0 + 30 * 86_400_000

    cfg = bp.BorosPaperConfig(
        starting_capital_usd=25_000.0,
        max_slots=2,
        max_hl_slots=2,
        max_cex_slots=2,
        slot_notional_usd=25_000.0,
        min_days_to_maturity=10.0,
        max_days_to_maturity=60.0,
        min_entry_edge_apr_pct=1.0,
        cex_min_entry_edge_apr_pct=1.0,
        min_spread_apr_pct=1.0,
        base_edge_apr_pct=0.5,
        jump_buffer_apr_pct=0.25,
        min_locked_roe_excess_over_tier0_pct=0.0,
        block_short_yu_below_hl_baseline=True,
        hl_baseline_floor_apr_pct=10.5,
        short_yu_bear_float_max_apr_pct=5.0,
        use_maker_entry_order=False,  # Taker mode -> must price at $25k L2 VWAP without double-counting entry_book_bps
        prefer_ewma_14d=True,
        use_market_margin_ratio=True,
        use_market_cost_model=True,
        scale_boros_fee_by_ttm=True,
        include_perp_hedge_cost=False,
    )
    # Below HL 10.5% floor (bid=9.0%): ewma_14d=4.0% (<5%) & ewma_72h=4.0% (<6%), BUT live floating=8.5% (>=8%) -> BLOCKED!
    mkts_blocked = [
        {
            "market_id": 101,
            "symbol": "HL-ETH-USDT0-26JUN",
            "name": "Hyperliquid ETH",
            "underlying": "ETH",
            "venue": "hyperliquid",
            "is_hyperliquid": True,
            "is_spread_market": False,
            "is_actionable": True,
            "collateral_symbol": "USDT0",
            "days_to_maturity": 30.0,
            "maturity_ts": mat_ts,
            "mark_apr_pct": 9.2,
            "best_bid_apr_pct": 9.1,
            "best_ask_apr_pct": 9.3,
            "bid_vwap_25k_apr_pct": 9.0,
            "ask_vwap_25k_apr_pct": 9.4,
            "floating_apr_pct": 8.5,
            "ewma_72h_floating_apr_pct": 4.0,
            "ewma_7d_floating_apr_pct": 4.0,
            "ewma_14d_floating_apr_pct": 4.0,
            "safe_margin_ratio": 0.03,
            "oi_usd": 5_000_000.0,
            "bid_depth_usd": 100_000.0,
            "ask_depth_usd": 100_000.0,
        }
    ]
    r_blk = bp.run_boros_paper_tick(
        state_dir=tmp_path / "b_blk", cfg=cfg, now_ms=t0, snapshot={"observed_at_ms": t0, "markets": mkts_blocked}
    )
    assert len(r_blk["state"]["positions"]) == 0

    # 2. Collateral dedup (USDT0 beats ETH-margined duplicate) + L2 VWAP entry pricing + persisted metadata + telemetry
    mkts_dedup = [
        {
            "market_id": 201,
            "symbol": "BN-ETH-ETH-26JUN",
            "name": "Binance ETH (ETH)",
            "underlying": "ETH",
            "venue": "binance",
            "is_hyperliquid": False,
            "is_spread_market": False,
            "is_actionable": True,
            "collateral_symbol": "WETH",
            "days_to_maturity": 30.0,
            "maturity_ts": mat_ts,
            "mark_apr_pct": 15.0,
            "best_bid_apr_pct": 14.8,
            "best_ask_apr_pct": 15.2,
            "bid_vwap_25k_apr_pct": 14.2,
            "ask_vwap_25k_apr_pct": 15.8,
            "floating_apr_pct": 9.0,
            "ewma_72h_floating_apr_pct": 9.0,
            "ewma_7d_floating_apr_pct": 8.5,
            "ewma_14d_floating_apr_pct": 8.0,
            "safe_margin_ratio": 0.03,
            "oi_usd": 5_000_000.0,
            "bid_depth_usd": 100_000.0,
            "ask_depth_usd": 100_000.0,
        },
        {
            "market_id": 202,
            "symbol": "BN-ETH-USDT0-26JUN",
            "name": "Binance ETH (USDT0)",
            "underlying": "ETH",
            "venue": "binance",
            "is_hyperliquid": False,
            "is_spread_market": False,
            "is_actionable": True,
            "collateral_symbol": "USDT0",
            "days_to_maturity": 30.0,
            "maturity_ts": mat_ts,
            "mark_apr_pct": 14.5,
            "best_bid_apr_pct": 14.3,
            "best_ask_apr_pct": 14.7,
            "bid_vwap_25k_apr_pct": 14.05,
            "ask_vwap_25k_apr_pct": 15.1,
            "floating_apr_pct": 9.0,
            "ewma_72h_floating_apr_pct": 9.0,
            "ewma_7d_floating_apr_pct": 8.5,
            "ewma_14d_floating_apr_pct": 8.0,
            "safe_margin_ratio": 0.03,
            "oi_usd": 5_000_000.0,
            "bid_depth_usd": 100_000.0,
            "ask_depth_usd": 100_000.0,
        },
    ]
    r_ok = bp.run_boros_paper_tick(
        state_dir=tmp_path / "b_ok", cfg=cfg, now_ms=t0, snapshot={"observed_at_ms": t0, "markets": mkts_dedup}
    )
    positions = r_ok["state"]["positions"]
    assert list(positions.keys()) == ["202"]
    pos = positions["202"]
    assert pos["entry_fixed_apr_pct"] == pytest.approx(14.05)
    assert pos["entry_spread_apr_pct"] == pytest.approx(14.05 - 9.0, abs=0.05)
    assert pos["maturity_ts"] == mat_ts
    assert pos["ewma_7d_apr_at_entry"] == pytest.approx(8.5)
    summary = r_ok["summary"]
    assert "basis_pnl_usd" in summary and "mtm_pnl_usd" in summary and "open_mtm_value_usd" in summary

    # Telemetry trade payload reads entry_spread_apr_pct cleanly from persisted Boros open/trades state
    td_root = tmp_path / "td_boros"
    (td_root / "hl_boros_paper").mkdir(parents=True, exist_ok=True)
    (td_root / "hl_boros_paper" / "state.json").write_text(json.dumps(r_ok["state"]), encoding="utf-8")
    pd.DataFrame(
        [
            {
                "ts_ms": t0,
                "action": "OPEN",
                "market_id": 202,
                "symbol": "BN-ETH-USDT0-26JUN",
                "side": "short_yu",
                "notional_usd": 25_000.0,
                "entry_spread_apr_pct": 5.05,
                "entry_fixed_apr_pct": 14.05,
                "cost_usd": 1.0,
            },
            {
                "ts_ms": t0 + 86_400_000,
                "action": "CLOSE",
                "market_id": 202,
                "symbol": "BN-ETH-USDT0-26JUN",
                "side": "short_yu",
                "notional_usd": 25_000.0,
                "hours_held": 24.0,
                "final_net_pnl_usd": 10.0,
                "cost_usd": 1.0,
            },
        ]
    ).to_parquet(td_root / "hl_boros_paper" / "trades.parquet", index=False)
    closed_trades = td.build_trades_payload(td_root, status="closed", strategy="boros_paper", window="all")["trades"]
    assert len(closed_trades) == 1
    assert closed_trades[0]["entry_spread_apr"] == pytest.approx(5.05, abs=0.05)


# ---------------------------------------------------------------------------
# Batch C: Micro-Alpha v2 & Testnet ALO Execution
# ---------------------------------------------------------------------------


def test_micro_alpha_v2_positive_only_and_h2_disabled() -> None:
    """Micro-Alpha v2 flags filter negative-funding :00 entries and disable H2 bounce cleanly."""
    cfg = ma.MicroAlphaPaperConfig(
        settlement_short_positive_funding_only=True,
        h2_bounce_enabled=False,
        settlement_min_pos_apr_pct=50.0,
    )
    assert cfg.settlement_short_positive_funding_only is True
    assert cfg.h2_bounce_enabled is False
    assert cfg.settlement_min_pos_apr_pct == pytest.approx(50.0)


def test_testnet_v4_blocked_coins_tiered_oracle_xs_source_and_alo_one_tick_retry(tmp_path: Path) -> None:
    """Testnet v4: 8 blocked coins, tiered 0.35%/0.15% oracle band, xs_funding_shock target loader, pure-ALO 1-tick passive retry."""
    for toxic in ("WLFI", "SKY", "PONS", "VVV", "TRUMP", "XMR", "LIT", "INJ"):
        assert toxic in ex.DEFAULT_TESTNET_BLOCKED_COINS

    limits = ex.RiskLimits(max_entry_oracle_dev_pct=0.15, max_major_entry_oracle_dev_pct=0.35)
    bbo = {
        "BTC": (100.20, 100.30, 1_796_000_000_000),  # mid=100.25 -> 0.25% dev
        "ARB": (1.0020, 1.0030, 1_796_000_000_000),  # mid=1.0025 -> 0.25% dev
    }
    ref_px = {"BTC": 100.0, "ARB": 1.0}
    blocked = ex.oracle_band_blocked_coins(bbo, ref_px, limits)
    assert "ARB" in blocked
    assert "BTC" not in blocked

    xs_path = tmp_path / "xs_state.json"
    xs_path.write_text(
        json.dumps(
            {
                "equity_usd": 10_000.0,
                "positions": {
                    "BTC": {"notional_usd": 2_000.0, "side": "long"},
                    "ETH": {"notional_usd": -2_000.0, "side": "short"},
                },
            }
        ),
        encoding="utf-8",
    )
    sa_path = tmp_path / "sa_state.json"
    sa_path.write_text(
        json.dumps(
            {
                "equity_usd": 10_000.0,
                "positions": {
                    "SOL/AVAX": {
                        "coin_a": "SOL",
                        "coin_b": "AVAX",
                        "sign_a": 1.0,
                        "notional_a_usd": 1_000.0,
                        "notional_b_usd": 1_000.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    w_xs = ex.resolve_executor_target_weights(
        None, None, signal_source="xs_funding_shock", xs_funding_shock_state_json=xs_path
    )
    assert w_xs["BTC"] == pytest.approx(0.20)
    assert w_xs["ETH"] == pytest.approx(-0.20)

    w_comb = ex.resolve_executor_target_weights(
        None,
        None,
        signal_source="stat_arb+xs_funding_shock",
        stat_arb_state_json=sa_path,
        xs_funding_shock_state_json=xs_path,
    )
    assert "BTC" in w_comb and "ETH" in w_comb and "SOL" in w_comb and "AVAX" in w_comb

    calls: list[list[ex.PlannedOrder]] = []

    class _MockAdapter:
        def place_bulk_alo_orders(self, batch: list[ex.PlannedOrder]) -> list[dict]:
            calls.append(list(batch))
            if len(calls) == 1:
                return [
                    {
                        "order": batch[0].to_dict(),
                        "status": "ok",
                        "response": {
                            "status": "ok",
                            "response": {
                                "data": {
                                    "statuses": [
                                        {"error": "Post only order would have immediately matched, bbo was 100.0"}
                                    ]
                                }
                            },
                        },
                    }
                ]
            return [
                {
                    "order": batch[0].to_dict(),
                    "status": "ok",
                    "response": {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 777}}]}}},
                }
            ]

    ord_buy = ex.PlannedOrder(
        coin="SOL",
        side="buy",
        sz=1.0,
        limit_px=100.0,
        reduce_only=False,
        notional_usd=100.0,
        child_index=0,
    )
    meta = {"SOL": ex.AssetSpec(coin="SOL", sz_decimals=2, max_leverage=10)}
    resps = ex._submit_alo_orders(_MockAdapter(), [ord_buy], meta=meta)
    assert len(calls) == 2
    assert calls[1][0].limit_px < calls[0][0].limit_px
    assert calls[1][0].tif == "Alo"
    assert ex._order_record_succeeded(resps[0]) is True

    jobs = {j.name: j for j in build_job_specs()}
    mm_cmd = jobs["mm_paper_queue"].build_command(Path("/app"), tmp_path, False)
    assert "--min-book-spread-bps" in mm_cmd and "4.0" in mm_cmd
    tn_cmd = jobs["testnet_executor"].build_command(Path("/app"), tmp_path, False)
    assert "--xs-funding-shock-state-json" in tn_cmd
    assert "--max-entry-spread-bps" in tn_cmd and "15.0" in tn_cmd
    assert "--max-major-oracle-dev-pct" in tn_cmd and "0.35" in tn_cmd



def test_pr145_codex_fixes_veto_independence_vwap_side_flag_and_hl_pagination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #145 Codex fixes: independent bid/ask vetoes, per-side VWAP cost flag, scheduler negative flag, incomplete HL pagination."""
    t0 = 1_796_400_000_000

    # 1. Conflicting liq_cascade_bias (+1.0 -> block ask) and h6_stress_bias (-1.0 -> block bid) suppress BOTH sides!
    book = mm.L2BookSnapshot("SOL", t0, 99.95, 100.05, 100.0, 100.0, 0.0, 100.0, 100.0, 10.0)
    spec = mm.AssetSpec("SOL", sz_decimals=2, max_leverage=10)
    p = mm.ASParams(min_book_spread_bps=0.0, require_book_half_spread_ge_calibrated=False, clamp_to_bbo=False)
    q_both = mm.compute_as_quotes(
        book,
        spec,
        inventory_sz=0.0,
        sigma_tau_bps=3.0,
        params=p,
        liq_cascade_bias=1.0,
        h6_stress_bias=-1.0,
    )
    assert q_both.bid_px is None and q_both.bid_sz == 0.0
    assert q_both.ask_px is None and q_both.ask_sz == 0.0

    # 2. Boros used_l2_vwap_entry tracks ONLY the selected entry side (bid VWAP present, ask VWAP missing -> long_yu keeps book cost!)
    cfg_b = bp.BorosPaperConfig(
        starting_capital_usd=25_000.0,
        max_slots=2,
        slot_notional_usd=25_000.0,
        min_days_to_maturity=10.0,
        max_days_to_maturity=60.0,
        min_entry_edge_apr_pct=1.0,
        min_spread_apr_pct=1.0,
        base_edge_apr_pct=0.5,
        jump_buffer_apr_pct=0.25,
        min_locked_roe_excess_over_tier0_pct=0.0,
        use_maker_entry_order=False,
        use_market_cost_model=True,
        scale_boros_fee_by_ttm=True,
        include_perp_hedge_cost=False,
    )
    mkt_partial_vwap = {
        "market_id": 301,
        "symbol": "HL-ETH-USDT0-26JUN",
        "name": "Hyperliquid ETH",
        "underlying": "ETH",
        "venue": "hyperliquid",
        "is_hyperliquid": True,
        "is_spread_market": False,
        "is_actionable": True,
        "collateral_symbol": "USDT0",
        "days_to_maturity": 30.0,
        "maturity_ts": int(t0 // 1000) + 30 * 86_400,
        "mark_apr_pct": 6.0,
        "best_bid_apr_pct": 5.8,
        "best_ask_apr_pct": 6.2,
        "bid_vwap_25k_apr_pct": 5.5,
        "ask_vwap_25k_apr_pct": None,  # Ask VWAP missing -> long_yu falls back to BBO raw_ask_apr!
        "floating_apr_pct": 14.0,
        "ewma_72h_floating_apr_pct": 14.0,
        "ewma_14d_floating_apr_pct": 14.0,
        "l2_half_spread_apr_pct": 0.40,
        "safe_margin_ratio": 0.03,
    }
    cand, rej, _, _ = bp._evaluate_candidate_full(mkt_partial_vwap, cfg_b, ewma_floating_apr_pct=14.0)
    assert rej is None and cand is not None
    assert cand["side"] == "long_yu"
    assert cand["used_l2_vwap_entry"] is False

    # 3. Scheduler emits declared Click flag --allow-negative-funding-settlement when HL_MICRO_ALPHA_POSITIVE_ONLY=false
    monkeypatch.setenv("HL_MICRO_ALPHA_POSITIVE_ONLY", "false")
    jobs = {j.name: j for j in build_job_specs()}
    ma_cmd = jobs["micro_alpha_paper"].build_command(Path("/app"), tmp_path, False)
    assert "--allow-negative-funding-settlement" in ma_cmd
    assert "--no-settlement-short-positive-funding-only" not in ma_cmd

    # 4. Incomplete HL fundingHistory pagination (page 1 succeeds 500 rows old, page 2 fails 500) returns (None, None, None)
    call_idx = {"n": 0}
    start_ms = t0 - 1_008 * 3_600_000

    def _hl_fail_page2(_req: httpx.Request) -> httpx.Response:
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            rows = [{"time": start_ms + h * 3_600_000, "fundingRate": "0.00001"} for h in range(500)]
            return httpx.Response(200, json=rows)
        return httpx.Response(500, json={"error": "upstream timeout"})

    with httpx.Client(transport=httpx.MockTransport(_hl_fail_page2)) as c:
        ew72, ew7d, ew14d = bff.fetch_hl_funding_ewma_14d_apr_pct(c, "ETH", now_ms=t0)
    assert (ew72, ew7d, ew14d) == (None, None, None)


    # 5. Selected-side VWAP flag must ALSO apply to entry hurdle & payback calculation (no double-charged entry_book_bps!)
    # With 30d TTM, l2_half_spread_apr_pct=4.0% (entry book = 32.9 bps), use_limit_exit_order=True (exit book = 16.4 bps),
    # and edge=2.2% APR: with VWAP removing entry_book_bps -> hurdle ~ 2.0%, ELIGIBLE; if entry_book_bps were double-charged
    # -> hurdle ~ 6.0%, falsely rejected!
    cfg_vwap_hurdle = bp.BorosPaperConfig(
        starting_capital_usd=25_000.0,
        max_slots=2,
        slot_notional_usd=25_000.0,
        min_days_to_maturity=10.0,
        max_days_to_maturity=60.0,
        min_entry_edge_apr_pct=1.0,
        min_spread_apr_pct=1.0,
        base_edge_apr_pct=0.5,
        jump_buffer_apr_pct=0.25,
        max_payback_ttm_share=0.50,
        min_locked_roe_excess_over_tier0_pct=0.0,
        use_maker_entry_order=False,
        use_limit_exit_order=True,
        use_market_cost_model=True,
        scale_boros_fee_by_ttm=True,
        include_perp_hedge_cost=False,
    )
    mkt_vwap_borderline = {
        "market_id": 302,
        "symbol": "HL-ETH-USDT0-26JUN",
        "name": "Hyperliquid ETH",
        "underlying": "ETH",
        "venue": "hyperliquid",
        "is_hyperliquid": True,
        "is_spread_market": False,
        "is_actionable": True,
        "collateral_symbol": "USDT0",
        "days_to_maturity": 30.0,
        "maturity_ts": int(t0 // 1000) + 30 * 86_400,
        "mark_apr_pct": 12.0,
        "best_bid_apr_pct": 11.5,
        "best_ask_apr_pct": 12.5,
        "bid_vwap_25k_apr_pct": 11.2,
        "ask_vwap_25k_apr_pct": 12.8,
        "floating_apr_pct": 22.0,
        "ewma_72h_floating_apr_pct": 22.0,
        "ewma_14d_floating_apr_pct": 22.0,
        "l2_half_spread_apr_pct": 4.0,  # Large book spread: double-charging would add +4.0% APR to hurdle!
        "taker_fee_bps": 5.0,
        "safe_margin_ratio": 0.03,
    }
    cand_vwap, rej_vwap, _, _ = bp._evaluate_candidate_full(mkt_vwap_borderline, cfg_vwap_hurdle, ewma_floating_apr_pct=22.0)
    assert rej_vwap is None and cand_vwap is not None
    assert cand_vwap["used_l2_vwap_entry"] is True
    # Confirm hurdle/payback without VWAP (ask_vwap=None -> BBO fallback charges entry_book_bps) rejects the same 9.2% edge
    mkt_no_vwap = {**mkt_vwap_borderline, "ask_vwap_25k_apr_pct": None, "best_ask_apr_pct": 12.8}
    cand_no_vwap, rej_no_vwap, _, _ = bp._evaluate_candidate_full(mkt_no_vwap, cfg_vwap_hurdle, ewma_floating_apr_pct=22.0)
    assert cand_no_vwap is None and rej_no_vwap is not None
