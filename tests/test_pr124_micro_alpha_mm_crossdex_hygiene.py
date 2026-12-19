"""Regression tests for PR #124: Micro-Alpha accounting + H2 bounce + intrahour ticks,
MM/T-KAN 5s calibration alignment + real +60s fill markouts + uniform lag warmup + model challengers,
and Cross-DEX full-capacity concave slicing + H1 combo EWMA closure + underwater ROE exit.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import pandas as pd
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_cross_dex_paper as cdp
from hl_quant import hl_lob_tkan as tkan
from hl_quant import hl_micro_alpha_paper as ma
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_onchain_event_alpha as ocea
from hl_quant import hl_telemetry_diagnostics as diag
from hl_quant import scheduler
from hl_quant.hl_liquidation_and_funding_alpha import (
    CoinLiquidationCluster,
    HourlyFundingMicroRow,
    LiquidationAndFundingAlphaSnapshot,
)
from scripts.analytics import run_hl_cross_dex_paper_tick as cd_cli
from scripts.analytics import run_hl_mm_paper_tick as mm_cli


def _micro_row(
    coin: str,
    *,
    mark_px: float = 100.0,
    funding_hourly_bps: float = 12.0,
    oi_usd: float = 50_000_000.0,
    cap_5m_bps: float = 10.0,
) -> HourlyFundingMicroRow:
    return HourlyFundingMicroRow(
        coin=coin,
        mark_px=mark_px,
        open_interest_usd=oi_usd,
        funding_hourly_bps=funding_hourly_bps,
        funding_apr_pct=funding_hourly_bps * 87.6,
        settlements_measured=10,
        avg_pre_5m_bps=0.0,
        avg_post_1m_bps=cap_5m_bps * 0.5,
        avg_post_5m_bps=cap_5m_bps * 0.8,
        net_capture_1m_bps=cap_5m_bps * 0.7,
        net_capture_5m_bps=cap_5m_bps,
        receiver_side="short" if funding_hourly_bps >= 0 else "long",
    )


def _dex_quote(
    dex: str,
    coin: str,
    *,
    funding_apr_pct: float,
    mark_px: float = 100.0,
    oracle_px: float | None = None,
    day_vol_usd: float = 20_000_000.0,
    oi_usd: float = 10_000_000.0,
    spread_bps: float = 1.0,
) -> cds.DexMarketQuote:
    return cds.DexMarketQuote(
        dex=dex,
        coin=coin,
        raw_symbol=coin,
        mark_px=mark_px,
        funding_rate_h=funding_apr_pct / (8760.0 * 100.0),
        funding_apr_pct=funding_apr_pct,
        day_vol_usd=day_vol_usd,
        oi_usd=oi_usd,
        spread_bps=spread_bps,
        oracle_px=mark_px if oracle_px is None else oracle_px,
    )


def test_pr124_micro_alpha_pure_funding_separation_and_scheduler_wiring(tmp_path: Path) -> None:
    """Micro-Alpha separates pure funding coupons from settlement price/hedge PnL and wires 4 intrahour ticks + 3.0 bps RT."""
    jobs = {j.name: j for j in scheduler.build_job_specs()}
    ma_job = jobs["micro_alpha_paper"]
    assert ma_job.minutes == (1, 5, 15, 56)
    assert ma_job.second_for_minute(56) == 30
    assert ma_job.second_for_minute(1) == 0
    assert ma_job.second_for_minute(5) == 0
    assert ma_job.second_for_minute(15) == 0
    ma_cmd = ma_job.build_command(Path("/repo"), tmp_path, False)
    assert ma_cmd[ma_cmd.index("--settlement-alo-rt-cost-bps") + 1] == "3.0"
    assert ma_cmd[ma_cmd.index("--h2-min-wall-usd") + 1] == "3000000"
    assert ma_cmd[ma_cmd.index("--h2-max-wall-dist-pct") + 1] == "5.0"
    assert ma_cmd[ma_cmd.index("--settlement-min-post-hour-close-minutes") + 1] == "15.0"
    assert "--onchain-snapshot-path" in ma_cmd

    # Open :00 settlement at 12:56:30 UTC (short SOL @ 100.0, funding +10 bps), close at 13:05:00 UTC @ 99.50.
    # Pure funding = $4,000 * 10 bps = +$4.00; directional price PnL = +$4,000 * (0.5/100) = +$20.00!
    t_open = 1_796_216_190_000  # 2026-12-02 12:56:30 UTC
    t_close = t_open + 510_000  # 13:05:00 UTC (crossed :00!)
    s_dir = tmp_path / "hl_micro_alpha_paper"
    cfg = ma.MicroAlphaPaperConfig(
        settlement_slot_notional_usd=4_000.0,
        settlement_min_capture_5m_bps=5.0,
        settlement_alo_rt_cost_bps=3.0,
        settlement_min_post_hour_close_minutes=5.0,
        min_tick_interval_ms=60_000,
    )
    snap_open = LiquidationAndFundingAlphaSnapshot(
        observed_at_ms=t_open,
        whales_scanned=5,
        whales_with_positions=2,
        liq_positions_count=2,
        clusters=[],
        funding_micro=[_micro_row("SOL", mark_px=100.0, funding_hourly_bps=10.0)],
    )
    r_open = ma.run_micro_alpha_paper_tick(state_dir=s_dir, cfg=cfg, now_ms=t_open, snapshot=snap_open)
    assert "SOL" in r_open["state"]["settlement_positions"]

    r_close = ma.run_micro_alpha_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=t_close,
        snapshot=snap_open,
        live_marks={"SOL": 99.5},
        settled_funding_hourly_bps={"SOL": 10.0},
    )
    assert r_close["tick"]["settlement_trades"] == 1
    assert r_close["tick"]["tick_funding_usd"] == pytest.approx(4.0, abs=1e-3)
    assert r_close["tick"]["tick_settlement_price_pnl_usd"] == pytest.approx(20.0, abs=1e-3)
    assert r_close["state"]["cum_funding_usd"] == pytest.approx(4.0, abs=1e-3)
    assert r_close["state"]["cum_settlement_price_pnl_usd"] == pytest.approx(20.0, abs=1e-3)
    assert r_close["summary"]["funding_pnl_usd"] == pytest.approx(4.0, abs=1e-3)
    assert r_close["summary"]["settlement_price_pnl_usd"] == pytest.approx(20.0, abs=1e-3)
    close_row = next(tr for tr in r_close["trades"] if tr["action"] == "SETTLEMENT_CLOSE")
    assert close_row["funding_pnl_usd"] == pytest.approx(4.0, abs=1e-3)
    assert close_row["basis_pnl_usd"] == pytest.approx(20.0, abs=1e-3)


def test_pr124_micro_alpha_h2_onchain_walls_and_wick_fill_with_sl_priority(tmp_path: Path) -> None:
    """H2 bounce ingests fresh 15m onchain_events walls, fills on 1m wicks, and prioritizes SL conservatively."""
    t0 = 1_796_210_000_000
    oc_path = tmp_path / "hl_onchain_events" / "latest_snapshot.json"
    oc_path.parent.mkdir(parents=True, exist_ok=True)
    oc_path.write_text(
        json.dumps(
            {
                "observed_at_ms": t0 - 60_000,
                "h2_events": [
                    {
                        "coin": "ETH",
                        "mark_px": 3_000.0,
                        "long_0_5_usd": 4_500_000.0,
                        "short_0_5_usd": 500_000.0,
                        "nearest_wall_pct": 2.0,
                        "nearest_long_dist_pct": 2.0,
                        "nearest_short_dist_pct": 4.2,
                        "cascade_bias": -0.8,
                        "ts_ms": t0 - 60_000,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    # Stale 12h hl_liq_funding_alpha snapshot must NOT have its snap_obs_ms masked by fresh onchain_events!
    liq_path = tmp_path / "hl_liq_funding_alpha" / "snapshot.json"
    liq_path.parent.mkdir(parents=True, exist_ok=True)
    liq_path.write_text(
        json.dumps({"observed_at_ms": t0 - 12 * 3_600_000, "clusters": [], "funding_micro": []}),
        encoding="utf-8",
    )
    s_dir = tmp_path / "hl_micro_alpha_paper"
    cfg = ma.MicroAlphaPaperConfig(
        h2_min_wall_usd=3_000_000.0,
        h2_max_wall_dist_pct=5.0,
        min_tick_interval_ms=60_000,
    )
    r0 = ma.run_micro_alpha_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=t0,
        snapshot_path=liq_path,
        onchain_snapshot_path=oc_path,
    )
    assert "ETH" in r0["state"]["positions"]
    eth_pos = r0["state"]["positions"]["ETH"]
    assert eth_pos["status"] == "resting_alo"
    assert eth_pos["side"] == "long"
    # snap_obs_ms stayed anchored to stale liq snapshot (not overwritten by onchain_events!)
    assert r0["state"]["snapshot_observed_at_ms"] == t0 - 12 * 3_600_000
    limit_px = float(eth_pos["limit_px"])
    sl_px = float(eth_pos["sl_px"])

    # Tick 1: mark already bounced back above limit_px, but 1m wick touched limit_px (above sl_px) -> FILLS!
    t1 = t0 + 300_000
    r1 = ma.run_micro_alpha_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=t1,
        snapshot_path=liq_path,
        onchain_snapshot_path=oc_path,
        live_marks={"ETH": limit_px * 1.002},
        live_candle_ranges={"ETH": (limit_px * 0.999, limit_px * 1.003)},
    )
    assert r1["state"]["positions"]["ETH"]["status"] == "open"
    assert any(tr["action"] == "FILL" and tr["reason"] == "alo_wall_bounce_wick_fill" for tr in r1["trades"])

    # Tick 2: wick dips below sl_px even though current mark recovered above tp_px -> conservative SL wins!
    t2 = t1 + 300_000
    r2 = ma.run_micro_alpha_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=t2,
        snapshot_path=liq_path,
        onchain_snapshot_path=oc_path,
        live_marks={"ETH": float(eth_pos["tp_px"]) * 1.005},
        live_candle_ranges={"ETH": (sl_px * 0.998, float(eth_pos["tp_px"]) * 1.006)},
    )
    assert "ETH" not in r2["state"]["positions"]
    close_h2 = next(tr for tr in r2["trades"] if tr["action"] == "CLOSE" and tr["sleeve"] == "h2_bounce")
    assert close_h2["reason"] == "stop_loss"
    assert close_h2["price"] == pytest.approx(sl_px, abs=1e-4)


def test_pr124_mm_calibration_5s_real_60s_markouts_and_challengers(tmp_path: Path) -> None:
    """MM calibration aligns to 5s horizon; +60s fill markouts resolve from real mid_px and track challengers."""
    jobs = {j.name: j for j in scheduler.build_job_specs()}
    cal_cmd = jobs["mm_calibration"].build_command(Path("/repo"), tmp_path, False)
    assert cal_cmd[cal_cmd.index("--horizon-sec") + 1] == "5.0"
    assert cal_cmd[cal_cmd.index("--adverse-horizon-sec") + 1] == "30.0"

    coin = "io:NVDA"
    t0 = 1_796_200_000_000
    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    (cal_dir / "calibration.json").write_text(
        json.dumps(
            {
                coin: {
                    "coin": coin,
                    "observed_at_ms": t0 - 30_000,
                    "adverse_term_bps": 4.0,
                    "maker_fee_bps": 0.3,
                    "implied_min_half_spread_bps": 4.3,
                    "empirical_sigma_tau_bps": 6.0,
                    "kappa_per_bp": 0.6,
                    "is_growth_mode": True,
                }
            }
        ),
        encoding="utf-8",
    )

    def _msg(ts_ms: int, mid: float) -> dict:
        return {
            "channel": "l2Book",
            "data": {
                "coin": coin,
                "time": ts_ms,
                "levels": [[{"px": f"{mid - 0.02:.4f}", "sz": "30.0"}], [{"px": f"{mid + 0.02:.4f}", "sz": "10.0"}]],
            },
        }

    params = mm.ASParams.retargeted_hip3_growth(
        hip3_growth_only=True,
        min_half_spread_bps=3.0,
        max_quoting_half_spread_bps=25.0,
        base_order_usd=100.0,
    )
    # t0: quote @ 100.00; t0+500ms: down sweep -10 bps fills resting bid (~99.95);
    # t0+65s: mid recovers to 100.05 -> REAL +60s markout is POSITIVE (~+9.7 bps), NOT synthetic -30 bps!
    ws_res = asyncio.run(
        mm.run_mm_paper_ws_loop(
            tmp_path,
            coins=(coin,),
            params=params,
            strict_adverse_fills=True,
            ws_messages=[
                _msg(t0, 100.0),
                _msg(t0 + 500, 99.90),
                _msg(t0 + 65_000, 100.05),
            ],
        )
    )
    s = ws_res["summaries"][coin]
    assert s["markout_60s_source"] == "realized_60s"
    assert s["realized_60s_fills_count"] >= 1
    assert s["vw_markout_60s_bps"] == s["realized_vw_markout_60s_bps"]
    assert s["vw_markout_60s_bps"] > 0.0  # real recovery (+~9.7 bps), NOT synthetic sqrt(12) negative penalty!
    assert s["synthetic_vw_markout_60s_bps"] < 0.0
    assert set(s["model_challengers"].keys()) == {"zero_ml", "linear_microprice", "tkan"}


def test_pr124_tkan_warmup_uses_uniform_time_buckets_without_step5_jump(tmp_path: Path) -> None:
    """warm_up_tkan_micro_burst samples uniform intervals (default steps=10 @ 1s) with zero 5.05s jump."""
    sig = inspect.signature(mm_cli.warm_up_tkan_micro_burst)
    assert sig.parameters["steps"].default == 10

    rng = np.random.default_rng(7)
    n = 120
    imb1 = rng.normal(0.0, 0.5, size=n)
    imb5 = rng.normal(0.0, 0.5, size=n)
    micro_d = 1.5 * imb1 + rng.normal(0.0, 0.2, size=n)
    sp = np.full(n, 4.0)
    y = 2.0 * imb1 + 1.0 * imb5 + rng.normal(0.0, 0.1, size=n)
    X_raw = np.column_stack([imb1, imb5, micro_d, sp])
    X_lag = np.hstack([X_raw, X_raw, X_raw])
    fc = tkan.TemporalKANSplineForecaster(lags=(0, 1, 4))
    fc.fit(X_lag, y)

    out_dir = tmp_path / "hl_mm_paper_queue"
    out_dir.mkdir(parents=True, exist_ok=True)
    tkan.save_tkan_models_atomic(out_dir / "tkan_models.json", {"xyz:NVDA": fc})

    observed_ts: list[int] = []
    orig_on_tick = tkan.OnlineTKANEngine.on_tick

    def _spy_on_tick(self, book, *, ts_ms=None, mid_px=None):
        observed_ts.append(int(ts_ms if ts_ms is not None else book.observed_ms))
        return orig_on_tick(self, book, ts_ms=ts_ms, mid_px=mid_px)

    class _FakeResp:
        status_code = 200

        def json(self) -> dict:
            return {"levels": [[{"px": "99.98", "sz": "20.0"}], [{"px": "100.02", "sz": "10.0"}]]}

    with (
        httpx.Client() as client,
        patch.object(client, "post", return_value=_FakeResp()),
        patch.object(tkan.OnlineTKANEngine, "on_tick", _spy_on_tick),
    ):
        updated = mm_cli.warm_up_tkan_micro_burst(
            tmp_path,
            client,
            coins=("xyz:NVDA",),
            out_subdir="hl_mm_paper_queue",
            steps=10,
            step_sleep_s=0.0,
        )
    assert updated == 10
    assert len(observed_ts) == 10
    diffs = [observed_ts[i + 1] - observed_ts[i] for i in range(len(observed_ts) - 1)]
    assert all(d == 1_000 for d in diffs)


def test_pr124_cross_dex_full_slot_concave_slicing_combo_ewma_and_underwater_roe(tmp_path: Path) -> None:
    """Cross-DEX unlocks full $5k slot via concave slicing, closes H1 combo EWMA bypass, and exits underwater ROE."""
    # 1. CLI defaults verified
    sig = inspect.signature(cd_cli.main)
    assert sig.parameters["min_streak_spacing_hours"].default.default == 2.0
    assert sig.parameters["combo_require_ewma_gate"].default.default is True
    assert sig.parameters["enable_underwater_roe_exit"].default.default is True

    # 2. Full $5,000 slot unlocked with child_clip_usd=1,750 when enable_concave_child_slicing=True
    t0 = 1_796_200_000_000
    hl_q = {"SOL": _dex_quote("hyperliquid", "SOL", funding_apr_pct=45.0, mark_px=100.0)}
    lt_q = {"SOL": _dex_quote("lighter", "SOL", funding_apr_pct=5.0, mark_px=100.0, day_vol_usd=10_000_000.0, oi_usd=5_000_000.0)}
    # Book depth: top level $2,000 @ tight 0.5 bps, level 2 $8,000 @ 10 bps away -> single $5k clip fails 5 bps cap,
    # whereas concave child slices (~$1,667 each) pass <= 5 bps AND deploy full $5,000 slot!
    shallow_top_book = (
        [(99.995, 20.0), (99.85, 80.0), (99.75, 100.0)],
        [(100.005, 20.0), (100.15, 80.0), (100.25, 100.0)],
    )

    def _fetcher(_v: str, _s: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        return shallow_top_book

    cfg_slice = cdp.CrossDexPaperConfig(
        slot_notional_usd=5_000.0,
        child_clip_usd=1_750.0,
        enable_concave_child_slicing=True,
        enable_adaptive_clip_sizing=True,
        max_l2_slip_bps=5.0,
        entry_apr_pct=35.0,
        combo_min_apr_pct=35.0,
        combo_require_ewma_gate=True,
        min_persistence_ticks=1,
        combo_min_persistence_ticks=1,
        enable_basis_carry_combo=False,
        use_ewma_entry_gate=True,
        min_streak_spacing_hours=0.0,
    )
    d_slice = tmp_path / "cd_slice"
    with httpx.Client() as client:
        r_slice = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=d_slice,
            cfg=cfg_slice,
            now_ms=t0,
            hl_quotes=hl_q,
            lighter_quotes=lt_q,
            extended_quotes={},
            book_fetcher=_fetcher,
        )
    assert "SOL" in r_slice["state"]["positions"]
    sol_pos = r_slice["state"]["positions"]["SOL"]
    assert sol_pos["leg_notional_usd"] == pytest.approx(5_000.0, abs=1.0)
    assert int(sol_pos.get("concave_slice_count", 1)) >= 2

    # 3. H1 combo loophole closed: high basis (+15 bps) + 40% live APR but cold EWMA (10% < 35%) MUST be rejected!
    d_combo = tmp_path / "cd_combo"
    d_combo.mkdir(parents=True, exist_ok=True)
    (d_combo / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 50_000.0,
                "equity_usd": 50_000.0,
                "hwm_equity_usd": 50_000.0,
                "last_tick_ms": t0 - 3_600_000,
                "positions": {},
                "ewma_apr_by_key": {"SOL@lighter:Short HL / Long lighter": 10.0},
            }
        ),
        encoding="utf-8",
    )
    combo_hl = {"SOL": _dex_quote("hyperliquid", "SOL", funding_apr_pct=45.0, mark_px=100.15)}
    combo_lt = {"SOL": _dex_quote("lighter", "SOL", funding_apr_pct=5.0, mark_px=100.0, day_vol_usd=10_000_000.0, oi_usd=5_000_000.0)}
    deep_hl = ([(100.145, 500.0)], [(100.155, 500.0)])
    deep_lt = ([(99.995, 500.0)], [(100.005, 500.0)])
    cfg_combo = cdp.CrossDexPaperConfig(
        entry_apr_pct=35.0,
        combo_min_apr_pct=35.0,
        combo_require_ewma_gate=True,
        enable_basis_carry_combo=True,
        combo_min_persistence_ticks=1,
        min_persistence_ticks=1,
        use_ewma_entry_gate=True,
        min_streak_spacing_hours=0.0,
    )
    with httpx.Client() as client:
        r_combo = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=d_combo,
            cfg=cfg_combo,
            now_ms=t0,
            hl_quotes=combo_hl,
            lighter_quotes=combo_lt,
            extended_quotes={},
            book_fetcher=lambda v, _s: deep_hl if v == "hyperliquid" else deep_lt,
        )
    assert r_combo["state"]["positions"] == {}
    assert r_combo["state"].get("gate_rejections", {}).get("ewma_gate", 0) >= 1

    # 4. Underwater ROE exit closes pair held >= 12h whose locked ROE trails Tier-0 benchmark!
    d_uw = tmp_path / "cd_uw"
    d_uw.mkdir(parents=True, exist_ok=True)
    (d_uw / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 50_000.0,
                "equity_usd": 50_000.0,
                "hwm_equity_usd": 50_000.0,
                "last_tick_ms": t0 - 3_600_000,
                "positions": {
                    "SOL": {
                        "coin": "SOL",
                        "other_dex": "lighter",
                        "raw_hl_symbol": "SOL",
                        "direction": "short_hl",
                        "hl_sign": -1.0,
                        "leg_notional_usd": 5_000.0,
                        "margin_locked_usd": 5_000.0,
                        "hl_qty": 50.0,
                        "other_qty": 50.0,
                        "entry_hl_px": 100.0,
                        "entry_other_px": 100.0,
                        "last_hl_px": 100.0,
                        "last_other_px": 100.0,
                        "entry_spread_apr_pct": 40.0,
                        "ewma_spread_apr_pct": 2.0,
                        "live_spread_apr_pct": 2.0,
                        "est_exit_cost_usd": 1.0,
                        "cum_funding_usd": 10.0,
                        "cum_basis_mtm_usd": 0.0,
                        "cum_cost_usd": 2.0,
                        "hours_held": 18.0,
                        "opened_ms": t0 - 18 * 3_600_000,
                        "payback_achieved": True,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    low_hl = {"SOL": _dex_quote("hyperliquid", "SOL", funding_apr_pct=3.0, mark_px=100.0)}
    low_lt = {"SOL": _dex_quote("lighter", "SOL", funding_apr_pct=1.0, mark_px=100.0, day_vol_usd=10_000_000.0, oi_usd=5_000_000.0)}
    cfg_uw = cdp.CrossDexPaperConfig(
        enable_underwater_roe_exit=True,
        underwater_roe_exit_min_hold_hours=12.0,
        underwater_roe_exit_gap_apr_pct=3.0,
        underwater_roe_exit_cost_mult=1.5,
        reserve_benchmark_apr_pct=10.0,
        exit_confirm_ticks=1,
        min_streak_spacing_hours=0.0,
    )
    with httpx.Client() as client:
        r_uw = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=d_uw,
            cfg=cfg_uw,
            now_ms=t0,
            hl_quotes=low_hl,
            lighter_quotes=low_lt,
            extended_quotes={},
            book_fetcher=lambda _v, _s: deep_lt,
            exit_only=True,
        )
    assert "SOL" not in r_uw["state"]["positions"]
    trades_uw = pd.read_parquet(d_uw / "trades.parquet")
    assert any("underwater_roe_exit" in str(r) for r in trades_uw["exit_reason"].tolist())


def test_pr124_codex_p2_h2_side_distances_no_funding_double_count_60s_bound_and_child_cap(
    tmp_path: Path,
) -> None:
    """Regression coverage for all 4 PR #124 Codex P2 review findings."""
    t0 = 1_796_210_000_000

    # 1. H2 producer emits side-specific distances; consumer never assigns smaller-side nearest_wall_pct to larger side
    cluster = CoinLiquidationCluster(
        coin="BTC",
        mark_px=100_000.0,
        whales_count=5,
        long_liq_0_2_usd=0.0,
        long_liq_2_5_usd=4_000_000.0,
        long_liq_5_10_usd=0.0,
        short_liq_0_2_usd=500_000.0,
        short_liq_2_5_usd=0.0,
        short_liq_5_10_usd=0.0,
        total_0_10_usd=4_500_000.0,
        nearest_long_liq_px=96_000.0,
        nearest_long_dist_pct=4.0,
        nearest_short_liq_px=100_500.0,
        nearest_short_dist_pct=0.5,
        cascade_bias="downside_cascade_magnet",
    )
    h2_rows = ocea.extract_h2_liq_events([cluster], ts_ms=t0, cfg=ocea.OnChainEventConfig())
    assert len(h2_rows) == 1
    assert h2_rows[0]["nearest_wall_pct"] == pytest.approx(0.5, abs=1e-3)
    assert h2_rows[0]["nearest_long_dist_pct"] == pytest.approx(4.0, abs=1e-3)
    assert h2_rows[0]["nearest_short_dist_pct"] == pytest.approx(0.5, abs=1e-3)

    oc_path = tmp_path / "hl_onchain_events" / "latest_snapshot.json"
    oc_path.parent.mkdir(parents=True, exist_ok=True)
    oc_path.write_text(json.dumps({"observed_at_ms": t0, "h2_events": h2_rows}), encoding="utf-8")
    _, loaded_clusters = ma._load_onchain_h2_clusters(tmp_path / "hl_micro_alpha_paper", oc_path, now_ms=t0)
    assert loaded_clusters[0]["nearest_long_dist_pct"] == pytest.approx(4.0, abs=1e-3)
    assert loaded_clusters[0]["nearest_short_dist_pct"] == pytest.approx(0.5, abs=1e-3)

    # Ambiguous legacy dual-sided event without side-specific distances must NOT guess nearest_wall_pct onto larger side
    legacy_path = tmp_path / "hl_onchain_events" / "legacy.json"
    legacy_path.write_text(
        json.dumps(
            {
                "observed_at_ms": t0,
                "h2_events": [
                    {
                        "coin": "BTC",
                        "mark_px": 100_000.0,
                        "long_0_5_usd": 4_000_000.0,
                        "short_0_5_usd": 500_000.0,
                        "nearest_wall_pct": 0.5,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    _, legacy_loaded = ma._load_onchain_h2_clusters(tmp_path / "hl_micro_alpha_paper", legacy_path, now_ms=t0)
    assert legacy_loaded[0]["nearest_long_dist_pct"] is None
    assert legacy_loaded[0]["nearest_short_dist_pct"] is None

    # 2. Realized +60s markout rejects late observations beyond bounded [60s, 75s] tolerance
    prev_pending = {
        "pending_60s_markouts": [
            {"ts_ms": t0, "side": "bid", "fill_px": 100.0, "notional_usd": 100.0, "fee_bps": 0.3, "count": 1}
        ]
    }
    late_res = mm._resolve_and_record_pending_60s_markouts(
        prev_pending,
        now_ms=t0 + 120_000,  # +120s > 75s tolerance -> must expire, NOT pollute realized_60s!
        mid_px=105.0,
        new_fills=[],
        synthetic_vw_60s_bps=-5.0,
    )
    assert late_res["realized_60s_fills_count"] == 0
    assert late_res["markout_60s_source"] == "synthetic_sqrt_fallback"
    assert late_res["pending_60s_markouts"] == []

    # 3. Cross-DEX enforces child_clip_usd cap even when required slice count exceeds cap_n
    hl_q = {"SOL": _dex_quote("hyperliquid", "SOL", funding_apr_pct=45.0, mark_px=100.0)}
    lt_q = {"SOL": _dex_quote("lighter", "SOL", funding_apr_pct=5.0, mark_px=100.0, day_vol_usd=10_000_000.0, oi_usd=5_000_000.0)}
    deep_book = ([(99.995, 500.0)], [(100.005, 500.0)])

    # 3a: $5k slot with $500 child cap & 180s window -> cap_n=7 slices of $500 ($3,500), NEVER uncapped $5k ALO!
    cfg_cap = cdp.CrossDexPaperConfig(
        slot_notional_usd=5_000.0,
        child_clip_usd=500.0,
        enable_concave_child_slicing=True,
        max_slice_exec_sec=180.0,
        replenishment_half_life_sec=15.0,
        entry_apr_pct=35.0,
        min_persistence_ticks=1,
        enable_basis_carry_combo=False,
        min_streak_spacing_hours=0.0,
    )
    with httpx.Client() as client:
        r_cap = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path / "cd_cap_multi",
            cfg=cfg_cap,
            now_ms=t0,
            hl_quotes=hl_q,
            lighter_quotes=lt_q,
            extended_quotes={},
            book_fetcher=lambda _v, _s: deep_book,
        )
    pos_cap = r_cap["state"]["positions"]["SOL"]
    assert pos_cap["concave_child_clip_usd"] <= 500.0 + 1e-6
    assert pos_cap["leg_notional_usd"] == pytest.approx(3_500.0, abs=1.0)
    assert pos_cap["concave_slice_count"] == 7

    # 3b: $5k slot with $500 child cap & 10s window (cap_n=1) -> downsizes strictly to $500 single clip!
    cfg_cap1 = cdp.CrossDexPaperConfig(
        slot_notional_usd=5_000.0,
        child_clip_usd=500.0,
        enable_concave_child_slicing=True,
        max_slice_exec_sec=10.0,
        replenishment_half_life_sec=15.0,
        entry_apr_pct=35.0,
        min_persistence_ticks=1,
        enable_basis_carry_combo=False,
        min_streak_spacing_hours=0.0,
    )
    with httpx.Client() as client:
        r_cap1 = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path / "cd_cap_single",
            cfg=cfg_cap1,
            now_ms=t0,
            hl_quotes=hl_q,
            lighter_quotes=lt_q,
            extended_quotes={},
            book_fetcher=lambda _v, _s: deep_book,
        )
    pos_cap1 = r_cap1["state"]["positions"]["SOL"]
    assert pos_cap1["leg_notional_usd"] <= 500.0 + 1e-6
    assert pos_cap1["concave_child_clip_usd"] <= 500.0 + 1e-6
    assert pos_cap1["concave_slice_count"] == 1

    # 4. Telemetry _extract_strategy_trades does NOT double-count funding_pnl_usd + settlement_capture_usd
    ma_dir = tmp_path / "paper" / "hl_micro_alpha_paper"
    ma_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "ts_ms": t0,
                "action": "SETTLEMENT_OPEN",
                "sleeve": "settlement",
                "coin": "SOL",
                "side": "short",
                "notional_usd": 4_000.0,
                "price": 100.0,
                "cost_usd": 0.6,
            },
            {
                "ts_ms": t0 + 510_000,
                "action": "SETTLEMENT_CLOSE",
                "sleeve": "settlement",
                "coin": "SOL",
                "side": "short",
                "notional_usd": 4_000.0,
                "price": 99.5,
                "cost_usd": 0.6,
                "funding_pnl_usd": 4.0,
                "settlement_capture_usd": 4.0,
                "basis_pnl_usd": 20.0,
                "net_pnl_usd": 23.4,
                "reason": "post_hour_settlement_close",
            },
            {
                "ts_ms": t0 + 3_600_000,
                "action": "SETTLEMENT_OPEN",
                "sleeve": "settlement",
                "coin": "ETH",
                "side": "short",
                "notional_usd": 4_000.0,
                "price": 3_000.0,
                "cost_usd": 0.6,
            },
            {
                "ts_ms": t0 + 4_110_000,
                "action": "SETTLEMENT_CLOSE",
                "sleeve": "settlement",
                "coin": "ETH",
                "side": "short",
                "notional_usd": 4_000.0,
                "price": 2_985.0,
                "cost_usd": 0.6,
                "funding_pnl_usd": 0.0,  # legacy pre-PR #124 row
                "settlement_capture_usd": 4.0,
                "basis_pnl_usd": 20.0,
                "net_pnl_usd": 23.4,
                "reason": "post_hour_settlement_close",
            },
        ]
    ).to_parquet(ma_dir / "trades.parquet", index=False)
    (ma_dir / "state.json").write_text(json.dumps({"equity_usd": 50_000.0, "positions": {}}), encoding="utf-8")
    closed_rows, _open_rows = diag._extract_strategy_trades(tmp_path / "paper", strategy="micro_alpha_paper")
    by_pair = {row["pair"]: row for row in closed_rows if row["status"] == "closed"}
    assert by_pair["SOL"]["gross_alpha_usd"] == pytest.approx(24.0, abs=1e-3)
    assert by_pair["ETH"]["gross_alpha_usd"] == pytest.approx(24.0, abs=1e-3)

    # 5. Challenger fills evaluate resting limits from placement mid, respect pause/spread-widen, and include non-adverse arrivals
    ch0 = mm._update_model_challengers(
        {},
        mid_px=100.0,
        microprice_px=100.0,
        tkan_tilt_bps=0.0,
        half_sp_bps=4.0,
        eff_maker_fee=0.3,
        move_bps=0.0,
        adverse_cost_bps=0.0,
        order_usd=100.0,
        non_adverse_fills_delta=0,
        active_quoting=True,
        had_resting_quote=False,
        quote_replaced=True,
    )
    assert ch0["zero_ml"]["fills"] == 0
    assert ch0["zero_ml"]["was_quoting"] is True
    assert ch0["zero_ml"]["last_half_sp_bps"] == pytest.approx(4.0, abs=1e-4)
    assert ch0["zero_ml"]["resting_bid_px"] == pytest.approx(99.96, abs=1e-5)

    # 5a: Adverse -10 bps sweep hits resting 4 bps bid (99.96) EVEN THOUGH current tick widens spread to 20 bps & pauses!
    # Exact fill-to-current-mid markout = ((99.90 - 99.96) / 99.96)*1e4 - 0.3 ≈ -6.302 bps (NO double-credit!).
    ch1 = mm._update_model_challengers(
        {"model_challengers": ch0},
        mid_px=99.90,
        microprice_px=99.90,
        tkan_tilt_bps=0.0,
        half_sp_bps=20.0,
        eff_maker_fee=0.3,
        move_bps=-10.0,
        adverse_cost_bps=10.0,
        order_usd=100.0,
        non_adverse_fills_delta=0,
        active_quoting=False,
        had_resting_quote=True,
        quote_replaced=False,
    )
    assert ch1["zero_ml"]["fills"] == 1
    assert ch1["zero_ml"]["avg_markout_bps"] == pytest.approx(-6.302, abs=0.01)
    assert ch1["zero_ml"]["net_pnl_usd"] == pytest.approx(-0.063, abs=1e-3)
    assert ch1["zero_ml"]["was_quoting"] is False
    assert ch1["zero_ml"]["resting_bid_px"] is None

    # 5b: Touching exact boundary (99.96 on 4 bps bid) -> markout is -0.3 bps (fee only, NOT +3.7 bps!)
    ch_touch = mm._update_model_challengers(
        {"model_challengers": ch0},
        mid_px=99.96,
        microprice_px=99.96,
        tkan_tilt_bps=0.0,
        half_sp_bps=4.0,
        eff_maker_fee=0.3,
        move_bps=-4.0,
        adverse_cost_bps=4.0,
        order_usd=100.0,
        non_adverse_fills_delta=0,
        active_quoting=True,
        had_resting_quote=True,
        quote_replaced=True,
    )
    assert ch_touch["zero_ml"]["fills"] == 1
    assert ch_touch["zero_ml"]["avg_markout_bps"] == pytest.approx(-0.3, abs=1e-3)

    # 5c: Cumulative multi-tick drift inside WS deadband (-0.75 bps then -3.5 bps = -4.25 bps) crosses resting 99.96 bid!
    ch_d1 = mm._update_model_challengers(
        {"model_challengers": ch0},
        mid_px=99.9925,
        microprice_px=99.9925,
        tkan_tilt_bps=0.0,
        half_sp_bps=4.0,
        eff_maker_fee=0.3,
        move_bps=-0.75,
        adverse_cost_bps=0.0,
        order_usd=100.0,
        non_adverse_fills_delta=0,
        active_quoting=True,
        had_resting_quote=True,
        quote_replaced=False,
    )
    assert ch_d1["zero_ml"]["fills"] == 0
    assert ch_d1["zero_ml"]["resting_bid_px"] == pytest.approx(99.96, abs=1e-5)
    ch_d2 = mm._update_model_challengers(
        {"model_challengers": ch_d1},
        mid_px=99.9575,
        microprice_px=99.9575,
        tkan_tilt_bps=0.0,
        half_sp_bps=4.0,
        eff_maker_fee=0.3,
        move_bps=-3.5,
        adverse_cost_bps=3.5,
        order_usd=100.0,
        non_adverse_fills_delta=0,
        active_quoting=True,
        had_resting_quote=True,
        quote_replaced=True,
    )
    assert ch_d2["zero_ml"]["fills"] == 1
    assert ch_d2["zero_ml"]["avg_markout_bps"] == pytest.approx(-0.55, abs=0.02)

    # 5d: Non-adverse intra-spread arrival with small positive adverse_cost_bps (0.0625) is INCLUDED net of bounded cost!
    ch_na = mm._update_model_challengers(
        {"model_challengers": ch0},
        mid_px=99.995,
        microprice_px=99.995,
        tkan_tilt_bps=0.0,
        half_sp_bps=4.0,
        eff_maker_fee=0.3,
        move_bps=-0.5,
        adverse_cost_bps=0.0625,
        order_usd=100.0,
        non_adverse_fills_delta=1,
        active_quoting=True,
        had_resting_quote=True,
        quote_replaced=True,
    )
    assert ch_na["zero_ml"]["fills"] == 1
    assert ch_na["zero_ml"]["avg_markout_bps"] == pytest.approx(4.0 - 0.3 - 0.0625, abs=1e-3)

    # 5e: Next tick while paused (had_resting_quote=False) -> MUST NOT record another fill!
    ch2 = mm._update_model_challengers(
        {"model_challengers": ch1},
        mid_px=99.70,
        microprice_px=99.70,
        tkan_tilt_bps=0.0,
        half_sp_bps=4.0,
        eff_maker_fee=0.3,
        move_bps=-15.0,
        adverse_cost_bps=15.0,
        order_usd=100.0,
        non_adverse_fills_delta=0,
        active_quoting=False,
        had_resting_quote=False,
        quote_replaced=False,
    )
    assert ch2["zero_ml"]["fills"] == 1

    # 6. Cross-DEX ordinary carry entry succeeds when combo_min_apr_pct > entry_apr_pct and only combo EWMA fails
    d_ord = tmp_path / "cd_ord_fallthrough"
    d_ord.mkdir(parents=True, exist_ok=True)
    (d_ord / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 50_000.0,
                "equity_usd": 50_000.0,
                "hwm_equity_usd": 50_000.0,
                "last_tick_ms": t0 - 3_600_000,
                "positions": {},
                "ewma_apr_by_key": {"SOL@lighter:Short HL / Long lighter": 40.0},
            }
        ),
        encoding="utf-8",
    )
    hl_ord = {"SOL": _dex_quote("hyperliquid", "SOL", funding_apr_pct=115.0, mark_px=100.15)}
    lt_ord = {"SOL": _dex_quote("lighter", "SOL", funding_apr_pct=5.0, mark_px=100.0, day_vol_usd=10_000_000.0, oi_usd=5_000_000.0)}
    deep_hl_ord = ([(100.145, 500.0)], [(100.155, 500.0)])
    deep_lt_ord = ([(99.995, 500.0)], [(100.005, 500.0)])
    cfg_ord = cdp.CrossDexPaperConfig(
        entry_apr_pct=20.0,
        combo_min_apr_pct=100.0,
        combo_require_ewma_gate=True,
        enable_basis_carry_combo=True,
        min_persistence_ticks=1,
        combo_min_persistence_ticks=1,
        use_ewma_entry_gate=True,
        min_streak_spacing_hours=0.0,
    )
    with httpx.Client() as client:
        r_ord = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=d_ord,
            cfg=cfg_ord,
            now_ms=t0,
            hl_quotes=hl_ord,
            lighter_quotes=lt_ord,
            extended_quotes={},
            book_fetcher=lambda v, _s: deep_hl_ord if v == "hyperliquid" else deep_lt_ord,
        )
    # EWMA updates to 0.35*110 + 0.65*40 = 64.5% (< 100% combo threshold, >= 20% ordinary carry threshold) -> OPENS!
    assert "SOL" in r_ord["state"]["positions"]

    # 7. High-frequency WS fills (1 fill / 500ms for 120s = 240 fills) MUST mature via 1s buckets, never evicted at 32s!
    st_hf: dict = {}
    for idx in range(240):
        step_ms = t0 + idx * 500
        # Price starts at 100.00, drifts up to 100.10 after 60s -> positive realized +60s bid markout!
        px_cur = 100.0 + (0.10 if idx >= 120 else 0.0)
        st_hf = mm._resolve_and_record_pending_60s_markouts(
            st_hf,
            now_ms=step_ms,
            mid_px=px_cur,
            new_fills=[("bid", 100.0, 100.0, 0.3, 1)],
            synthetic_vw_60s_bps=-5.0,
        )
    assert st_hf["markout_60s_source"] == "realized_60s"
    assert st_hf["realized_60s_fills_count"] >= 100
    assert st_hf["realized_vw_markout_60s_bps"] > 0.0
    assert len(st_hf["pending_60s_markouts"]) <= 160

    # 8. Legacy Micro-Alpha state.json migration idempotently splits cum_funding_usd ($24) -> $4 funding + $20 price PnL
    mig_dir = tmp_path / "hl_micro_alpha_legacy_mig"
    mig_dir.mkdir(parents=True, exist_ok=True)
    mig_state_path = mig_dir / "state.json"
    mig_state_path.write_text(
        json.dumps(
            {
                "starting_capital_usd": 50_000.0,
                "equity_usd": 50_024.0,
                "cum_funding_usd": 24.0,
                "cum_settlement_capture_usd": 4.0,
                "positions": {},
                "settlement_positions": {},
            }
        ),
        encoding="utf-8",
    )
    migrated = ma._load_or_init_state(mig_state_path, ma.MicroAlphaPaperConfig())
    assert migrated["cum_funding_usd"] == pytest.approx(4.0, abs=1e-4)
    assert migrated["cum_settlement_price_pnl_usd"] == pytest.approx(20.0, abs=1e-4)
    assert migrated["cum_settlement_capture_usd"] == pytest.approx(4.0, abs=1e-4)
    # Persist & reload: second load must be idempotent (no double migration!)
    mig_state_path.write_text(json.dumps(migrated), encoding="utf-8")
    reloaded = ma._load_or_init_state(mig_state_path, ma.MicroAlphaPaperConfig())
    assert reloaded["cum_funding_usd"] == pytest.approx(4.0, abs=1e-4)
    assert reloaded["cum_settlement_price_pnl_usd"] == pytest.approx(20.0, abs=1e-4)
