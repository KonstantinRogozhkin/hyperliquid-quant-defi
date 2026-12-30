"""Regression tests for PR B: Micro-Alpha live scan/Tier-2 OI/telemetry sign, MM calibrated floor/adverse cooldown/US Open, Boros TTM fee & underwater exit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from hl_quant import hl_boros_paper as bp
from hl_quant import hl_micro_alpha_paper as ma
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_telemetry_diagnostics as td


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_micro_alpha_live_micro_rows_and_tier2_oi_sizing(tmp_path: Path) -> None:
    """Live causal micro rows refresh stale 4h snapshots; Tier-2 OI ($5M-$10M) sizes at 0.45x with stricter SNR & spread cap."""
    state_dir = tmp_path / "hl_micro_alpha_paper"
    # 2026-12-03 19:56:30 UTC (inside :54:00..:59:45 window)
    ts_ms = 1_796_327_790_000
    stale_snap = {
        "observed_at_ms": ts_ms - 8 * 3_600_000,  # stale 8h snapshot (> max_snapshot_age_hours=6h)
        "clusters": [],
        "funding_micro": [
            {
                "coin": "STALEONLY",
                "mark_px": 3.0,
                "open_interest_usd": 25_000_000.0,
                "funding_hourly_bps": 5.0,
                "funding_apr_pct": 438.0,
                "settlements_measured": 12,
                "net_capture_1m_bps": 18.0,
                "net_capture_5m_bps": 18.0,
                "receiver_side": "short",
            }
        ],
    }
    live_rows = [
        {
            "coin": "WLFI",
            "mark_px": 0.20,
            "open_interest_usd": 6_500_000.0,  # Tier-2 band ($5M..$10M)
            "funding_hourly_bps": 4.9,  # ~429% APR
            "funding_apr_pct": 429.2,
            "settlements_measured": 12,
            "net_capture_1m_bps": 14.0,
            "net_capture_5m_bps": 14.0,
            "receiver_side": "short",
        },
        {
            "coin": "WIDESP",
            "mark_px": 1.0,
            "open_interest_usd": 6_000_000.0,  # Tier-2 but BBO spread 18 bps > 10 bps cap
            "funding_hourly_bps": 5.0,
            "funding_apr_pct": 438.0,
            "settlements_measured": 12,
            "net_capture_1m_bps": 16.0,
            "net_capture_5m_bps": 16.0,
            "receiver_side": "short",
        },
        {
            "coin": "LOWSNR",
            "mark_px": 2.0,
            "open_interest_usd": 6_200_000.0,  # Tier-2: SNR=10/60=0.167 passes Tier-1 (0.15) but fails Tier-2 (0.18)
            "funding_hourly_bps": 4.0,
            "funding_apr_pct": 350.4,
            "settlements_measured": 12,
            "net_capture_1m_bps": 10.0,
            "net_capture_5m_bps": 10.0,
            "receiver_side": "short",
        },
    ]
    cfg = ma.MicroAlphaPaperConfig(
        settlement_slot_notional_usd=4_000.0,
        settlement_min_oi_usd=10_000_000.0,
        settlement_tier2_min_oi_usd=5_000_000.0,
        settlement_tier2_slot_scale=0.45,
        settlement_tier2_min_snr=0.18,
        settlement_tier2_max_spread_bps=10.0,
        settlement_min_capture_1m_bps=5.0,
        settlement_min_capture_5m_bps=5.0,
        settlement_min_abs_apr_pct=50.0,
        settlement_min_snr=0.15,
        settlement_beta_hedge=True,
        settlement_enable_residual_vol_sizing=True,
        settlement_target_residual_vol_18m_bps=35.0,
        settlement_fail_closed_missing_residual_vol=True,
        enforce_settlement_entry_window=True,
        max_snapshot_age_hours=6.0,
    )
    res = ma.run_micro_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=ts_ms,
        snapshot=stale_snap,
        live_marks={"BTC": 60_000.0, "WLFI": 0.20, "WIDESP": 1.0, "LOWSNR": 2.0, "STALEONLY": 3.0},
        live_funding_hourly_bps={"BTC": 0.1, "WLFI": 4.9, "WIDESP": 5.0, "LOWSNR": 4.0, "STALEONLY": 5.0},
        live_betas={"WLFI": 1.0, "WIDESP": 1.0, "LOWSNR": 1.0, "STALEONLY": 1.0},
        live_residual_vol_18m_bps={"WLFI": 35.0, "WIDESP": 35.0, "LOWSNR": 55.0, "STALEONLY": 35.0},
        live_funding_micro_rows=live_rows,
        live_oi_usd={"WLFI": 6_500_000.0, "WIDESP": 6_000_000.0, "LOWSNR": 6_200_000.0, "STALEONLY": 25_000_000.0},
        live_bbo_spread_bps={"WLFI": 4.0, "WIDESP": 18.0, "LOWSNR": 4.0, "STALEONLY": 2.0},
    )
    spos = res["state"]["settlement_positions"]
    assert "WLFI" in spos
    assert "WIDESP" not in spos
    assert "LOWSNR" not in spos
    # Unrefreshed coin from expired snapshot must NOT inherit live freshness exemption!
    assert "STALEONLY" not in spos
    stale_rej = [
        r for r in (res["state"].get("recent_gate_rejections") or [])
        if r.get("symbol") == "STALEONLY" and r.get("reason_raw") == "stale_snapshot"
    ]
    assert len(stale_rej) >= 1
    # vol_scale=1.0 (rvol=35/35), tier_slot_scale=0.45 -> $4,000 * 0.45 = $1,800
    assert spos["WLFI"]["notional_usd"] == pytest.approx(1_800.0, rel=1e-3)


def test_micro_alpha_long_settlement_telemetry_roe_sign(tmp_path: Path) -> None:
    """Long :00 settlement trades receiving negative funding report positive locked ROE (not -229%)."""
    data_root = tmp_path / "paper"
    ma_dir = data_root / "hl_micro_alpha_paper"
    t0 = 1_796_327_790_000
    _write_json(
        ma_dir / "state.json",
        {
            "equity_usd": 25_100.0,
            "starting_capital_usd": 25_000.0,
            "last_tick_ms": t0,
            "positions": {},
            "settlement_positions": {
                "STRK": {
                    "coin": "STRK",
                    "side": "long",
                    "notional_usd": 4_000.0,
                    "margin_locked_usd": 1_500.0,
                    "entry_mark_px": 0.40,
                    "funding_hourly_bps": -0.981,
                    "entry_funding_apr_pct": -85.94,
                    "opened_ms": t0,
                    "settlement_hour_ms": t0 + 210_000,
                }
            },
        },
    )
    trades_df = pd.DataFrame(
        [
            {
                "ts_ms": t0 - 3_600_000,
                "sleeve": "settlement_00",
                "action": "SETTLEMENT_OPEN",
                "coin": "STRK",
                "side": "long",
                "notional_usd": 4_000.0,
                "cost_usd": 1.2,
                "spread_apr_pct": -85.94,  # legacy negative signed entry APR
                "margin_locked_usd": 1_500.0,
            },
            {
                "ts_ms": t0 - 2_400_000,
                "sleeve": "settlement_00",
                "action": "SETTLEMENT_CLOSE",
                "coin": "STRK",
                "side": "long",
                "notional_usd": 4_000.0,
                "cost_usd": 1.2,
                "final_net_pnl_usd": 18.5,
                "hours_held": 0.31,
                "reason": "realized_settlement_exit",
            },
        ]
    )
    trades_df.to_parquet(ma_dir / "trades.parquet", index=False)

    payload = td.build_trades_payload(data_root, strategy="micro_alpha_paper", status="all")
    rows = payload.get("trades") or []
    open_strk = [r for r in rows if r.get("status") == "open" and r.get("pair") == "STRK"]
    closed_strk = [r for r in rows if r.get("status") == "closed" and r.get("pair") == "STRK"]
    assert len(open_strk) == 1
    assert open_strk[0]["entry_decision_audit"]["locked_roe_at_entry_pct"] == pytest.approx(229.17, abs=0.5)
    assert open_strk[0]["capital_efficiency"]["gross_roe_on_locked_pct"] > 200.0
    assert len(closed_strk) == 1
    assert closed_strk[0]["entry_decision_audit"]["locked_roe_at_entry_pct"] == pytest.approx(229.17, abs=0.5)


def test_mm_paper_queue_enforces_calibrated_min_half_spread_and_us_open_surcharge(tmp_path: Path) -> None:
    """run_mm_paper_queue_tick passes calibrated_min_half_spread_bps and widens HIP-3 quotes during NY 09:30-10:30 open (DST-aware)."""
    data_root = tmp_path / "paper"
    # Thursday 2026-12-03 14:45 UTC = 09:45 EST (inside US equity open during standard time)
    us_open_est_ms = 1_796_309_100_000
    # Thursday 2026-12-03 13:45 UTC = 08:45 EST (pre-open during standard time)
    pre_open_est_ms = 1_796_305_500_000
    # Thursday 2026-07-02 13:45 UTC = 09:45 EDT (inside US equity open during daylight time)
    us_open_edt_ms = 1_782_999_900_000
    # Thursday 2026-07-02 14:45 UTC = 10:45 EDT (post-open during daylight time)
    post_open_edt_ms = 1_783_003_500_000
    assert mm._is_us_equity_open_window(us_open_est_ms) is True
    assert mm._is_us_equity_open_window(pre_open_est_ms) is False
    assert mm._is_us_equity_open_window(us_open_edt_ms) is True
    assert mm._is_us_equity_open_window(post_open_edt_ms) is False

    # Thursday 2026-12-03 18:00 UTC (outside US equity open)
    normal_ms = 1_796_320_800_000

    _write_json(
        data_root / "hl_mm_calibration" / "calibration.json",
        {
            "xyz:NET": {
                "coin": "xyz:NET",
                "calibration_ok": True,
                "observed_at_ms": us_open_est_ms - 600_000,
                "implied_min_half_spread_bps": 4.0,
                "empirical_sigma_tau_bps": 8.0,
                "kappa_per_bp": 0.40,
                "adverse_term_bps": 2.0,
            }
        },
    )
    snap = {"xyz:NET": ([(99.99, 50.0)], [(100.01, 50.0)])}  # tight 2 bps book spread (1 bp half-spread)
    params = mm.ASParams(
        hip3_growth_mode=True,
        maker_fee_bps=0.30,
        min_edge_bps=1.0,
        min_book_spread_bps=0.5,
        max_quoting_half_spread_bps=15.0,
        require_fresh_calibration=True,
        us_open_toxicity_mult=1.5,
    )
    # Normal UTC hour: calibrated floor (4.0 + 1.0 = 5.0 bps) must push bid/ask >= ~5 bps from mid (NOT 1.3 bps!)
    res_norm = mm.run_mm_paper_queue_tick(
        data_root,
        coins=("xyz:NET",),
        snapshots=snap,
        params=params,
        now_ms=normal_ms,
        out_subdir="mm_norm",
    )
    s_norm = res_norm["summaries"]["xyz:NET"]
    assert s_norm["paused"] is False
    norm_half_bps = (s_norm["last_ask_px"] - s_norm["last_bid_px"]) / (2.0 * s_norm["last_mid_px"]) * 1e4
    assert norm_half_bps >= 4.9

    # US Open window (09:45 EST = 14:45 UTC): 1.5x toxicity surcharge widens quotes further vs normal hour
    res_open = mm.run_mm_paper_queue_tick(
        data_root,
        coins=("xyz:NET",),
        snapshots=snap,
        params=params,
        now_ms=us_open_est_ms,
        out_subdir="mm_open",
    )
    s_open = res_open["summaries"]["xyz:NET"]
    assert s_open["paused"] is False
    open_half_bps = (s_open["last_ask_px"] - s_open["last_bid_px"]) / (2.0 * s_open["last_mid_px"]) * 1e4
    assert open_half_bps > norm_half_bps
    assert s_open["avg_half_spread_bps"] > s_norm["avg_half_spread_bps"]

    # Price move strictly between normal quote distance and widened US-Open quote distance:
    # sweeps the normal quote (adverse fill = 1), but does NOT falsely sweep the widened US-Open quote (adverse fill = 0)!
    mid_move_bps = 0.5 * (norm_half_bps + open_half_bps)
    moved_mid = 100.0 * (1.0 + mid_move_bps / 1e4)
    snap_moved = {"xyz:NET": ([(moved_mid - 0.01, 50.0)], [(moved_mid + 0.01, 50.0)])}
    res_norm_m = mm.run_mm_paper_queue_tick(
        data_root,
        coins=("xyz:NET",),
        snapshots=snap_moved,
        params=params,
        now_ms=normal_ms + 5_000,
        out_subdir="mm_norm",
    )
    res_open_m = mm.run_mm_paper_queue_tick(
        data_root,
        coins=("xyz:NET",),
        snapshots=snap_moved,
        params=params,
        now_ms=us_open_est_ms + 5_000,
        out_subdir="mm_open",
    )
    assert res_norm_m["summaries"]["xyz:NET"]["adverse_fills_count"] == 1
    assert res_open_m["summaries"]["xyz:NET"]["adverse_fills_count"] == 0


def test_mm_adverse_markout_pause_cooldown_recovery_and_profitable_tkan_exemption(tmp_path: Path) -> None:
    """Adverse markout pause recovers after cooldown (no permanent deadlock), and net-profitable high-IC T-KAN symbols stay active."""
    data_root = tmp_path / "paper"
    out_dir = data_root / "hl_mm_paper_queue"
    t0 = 1_796_320_800_000
    t_after_cd = t0 + 65 * 60_000  # 65m > 60m cooldown

    _write_json(
        data_root / "hl_mm_calibration" / "calibration.json",
        {
            "xyz:NET": {
                "coin": "xyz:NET",
                "calibration_ok": True,
                "observed_at_ms": t_after_cd - 300_000,
                "implied_min_half_spread_bps": 2.5,
                "empirical_sigma_tau_bps": 8.0,
                "kappa_per_bp": 0.40,
                "adverse_term_bps": 1.5,
            },
            "io:NBIS": {
                "coin": "io:NBIS",
                "calibration_ok": True,
                "observed_at_ms": t_after_cd - 300_000,
                "implied_min_half_spread_bps": 2.5,
                "empirical_sigma_tau_bps": 8.0,
                "kappa_per_bp": 0.40,
                "adverse_term_bps": 1.5,
            },
        },
    )
    _write_json(
        out_dir / "summary.json",
        {
            "equity_usd": 10_001.5,
            "observed_at_ms": t0,
            "summaries": {
                "xyz:NET": {
                    "coin": "xyz:NET",
                    "fills_count": 15,
                    "ewma_markout_bps": -6.0,  # <= -5.0 threshold, paused 65 min ago
                    "vw_markout_5s_bps": -6.0,
                    "net_pnl_usd": -0.5,
                    "paused": True,
                    "halt_reason": "adverse_markout_pause:-6.00bps<=-5.00bps",
                    "adverse_pause_since_ms": t0,
                    "observed_at_ms": t0,
                    "last_mid_px": 100.0,
                },
                "io:NBIS": {
                    "coin": "io:NBIS",
                    "fills_count": 20,
                    "ewma_markout_bps": -5.5,  # <= -5.0, but net profitable + strong T-KAN IC >= 0.10
                    "vw_markout_5s_bps": -5.5,
                    "net_pnl_usd": 1.57,
                    "paused": False,
                    "observed_at_ms": t_after_cd - 60_000,
                    "last_mid_px": 50.0,
                },
            },
        },
    )

    class _FakeMonitor:
        min_samples = 20
        _pairs = [(1.0, 1.0)] * 25

        def snapshot(self) -> Any:
            return type("Snap", (), {"rolling_ic": 0.36, "confidence_scale": 1.0, "decayed": False})()

    params = mm.ASParams(
        hip3_growth_mode=True,
        maker_fee_bps=0.30,
        min_edge_bps=1.0,
        min_book_spread_bps=0.5,
        max_quoting_half_spread_bps=15.0,
        require_fresh_calibration=True,
        paper_adverse_pause_bps=-5.0,
        paper_adverse_pause_cooldown_min=60.0,
    )
    snap = {
        "xyz:NET": ([(99.98, 50.0)], [(100.02, 50.0)]),
        "io:NBIS": ([(49.99, 50.0)], [(50.01, 50.0)]),
    }
    res = mm.run_mm_paper_queue_tick(
        data_root,
        coins=("xyz:NET", "io:NBIS"),
        snapshots=snap,
        params=params,
        now_ms=t_after_cd,
        out_subdir="hl_mm_paper_queue",
        alpha_decay_monitors={"io:NBIS": _FakeMonitor()},  # type: ignore[dict-item]
    )
    net_s = res["summaries"]["xyz:NET"]
    nbis_s = res["summaries"]["io:NBIS"]
    # xyz:NET recovered after 65m cooldown with decayed ewma_markout_bps > -5.0 AND persisted recovery probe target
    assert net_s["paused"] is False
    assert net_s["ewma_markout_bps"] > -5.0
    assert net_s["adverse_pause_since_ms"] is None
    assert net_s["adverse_recovery_until_fills"] == 17  # prev_fills=15 + 2 probe fills

    # Next zero-fill tick MUST retain defensive recovery mode (1.35x tox, 0.50x size), NOT revert immediately
    should_p2, _ps2, _mk2, tox2, sz2, rec2 = mm._resolve_adverse_markout_pause_state(
        prev_s=net_s,
        ts_ms=t_after_cd + 1_000,
        prev_fills=15,
        prev_mk=float(net_s["ewma_markout_bps"]),
        tkan_alpha_ic=0.0,
        coin_params=params,
    )
    assert should_p2 is False
    assert tox2 == pytest.approx(1.35)
    assert sz2 == pytest.approx(0.50)
    assert rec2 == 17

    # Once 2 fresh fills complete (prev_fills >= 17) with healthy markout, normal size & spread resume
    should_p3, _ps3, _mk3, tox3, sz3, rec3 = mm._resolve_adverse_markout_pause_state(
        prev_s=net_s,
        ts_ms=t_after_cd + 60_000,
        prev_fills=17,
        prev_mk=-2.0,
        tkan_alpha_ic=0.0,
        coin_params=params,
    )
    assert should_p3 is False
    assert tox3 == pytest.approx(1.0)
    assert sz3 == pytest.approx(1.0)
    assert rec3 is None

    # io:NBIS stayed active due to net_pnl > 0 + T-KAN IC >= 0.10
    assert nbis_s["paused"] is False


def test_live_settlement_scan_fails_closed_without_funding_history_and_uses_maker_basis(monkeypatch: pytest.MonkeyPatch) -> None:
    """Live scan skips coins when fundingHistory fails (no look-ahead) and keeps maker-fee basis even in taker mode."""
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "analytics" / "run_hl_micro_alpha_paper_tick.py"
    spec = importlib.util.spec_from_file_location("run_hl_micro_alpha_paper_tick", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    base_ms = 1_796_328_000_000  # exact hour
    fake_candles = [
        {"t": base_ms - (h * 3_600_000) + (m * 60_000), "o": "10.0", "c": "10.0"}
        for h in range(1, 8)
        for m in (-5, 0, 4)
    ]

    class _FakeResp:
        def __init__(self, status_code: int, payload: Any) -> None:
            self.status_code = status_code
            self._payload = payload

        def json(self) -> Any:
            return self._payload

    class _FailFundingClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_FailFundingClient":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(self, _url: str, json: dict[str, Any]) -> _FakeResp:  # noqa: A002
            if json.get("type") == "candleSnapshot":
                return _FakeResp(200, fake_candles)
            return _FakeResp(503, {"error": "temporarily unavailable"})

    monkeypatch.setattr(mod.httpx, "Client", _FailFundingClient)
    rows = mod._fetch_live_settlement_micro_rows(
        {"TEST": 10.0},
        {"TEST": 10.0},
        {"TEST": 20_000_000.0},
        now_ms=base_ms,
        min_abs_apr_pct=50.0,
        min_oi_usd=5_000_000.0,
        round_trip_maker_bps=3.0,
    )
    assert rows == []

    # Verify CLI passes maker-fee basis (or ALO RT override) even when settlement_use_maker_alo=False (no double taker fee subtraction)
    from hl_quant.apps.micro_alpha import cli_tick

    src_text = Path(cli_tick.__file__).read_text(encoding="utf-8")
    assert "round_trip_maker_bps=cfg.effective_settlement_rt_cost_bps" in src_text
    assert mod.mapaper.MicroAlphaPaperConfig(settlement_use_maker_alo=False).effective_settlement_rt_cost_bps == pytest.approx(3.0)


def test_boros_ttm_scaled_standalone_fee_model_and_underwater_positive_sub_tier0_exit(tmp_path: Path) -> None:
    """Standalone TTM-scaled Boros YU fees avoid fake 19 bps flat charges; positive sub-Tier-0 underwater positions exit after 24h."""
    cfg_ttm = bp.BorosPaperConfig(
        perp_round_trip_cost_bps=9.0,
        boros_fee_bps=10.0,
        scale_boros_fee_by_ttm=True,
        include_perp_hedge_cost=False,
        use_limit_exit_order=True,
    )
    rt_bps, entry_bps, exit_bps, eff_perp, _ = bp._effective_boros_cost_bps(21.0, cfg_ttm)
    assert eff_perp == 0.0
    # 21/365 * 10 = 0.575 bps Boros fee + 0.5 entry + 0.25 limit exit -> ~1.18 bps RT (vs 19.0 bps flat!)
    assert 1.0 <= rt_bps <= 2.0
    assert entry_bps < 1.5 and exit_bps < 1.0

    # Verify underwater exit of positive-edge but sub-Tier-0 locked ROE (id=128 case: +2.47% ROE vs 11.21% Tier-0)
    state_dir = tmp_path / "hl_boros_paper"
    t0 = 1_796_200_000_000
    t_now = t0 + int(26.0 * 3_600_000)  # 26h held (< 48h min_hold_hours_before_exit, >= 24h capped underwater hold)
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 25_000.0,
            "equity_usd": 24_950.0,
            "last_tick_ms": t_now - 3_600_000,
            "last_idle_accrual_ms": t_now - 3_600_000,
            "positions": {
                "128": {
                    "market_id": "128",
                    "name": "HYPE-HL-YU",
                    "symbol": "HYPE",
                    "underlying": "HYPE",
                    "side": "long_yu",
                    "notional_usd": 5_000.0,
                    "collateral_posted_usd": 1_250.0,
                    "margin_locked_usd": 1_250.0,
                    "entry_fixed_apr_pct": 8.0,
                    "last_floating_apr_pct": 9.0,
                    "ewma_floating_apr_pct": 9.0,
                    "last_mark_apr_pct": 8.38,  # forward_edge_from_mark = +0.62% > 0 -> rem_locked_roe = +2.48% << 11.21% Tier-0!
                    "days_to_maturity": 24.0,
                    "entry_days_to_maturity": 25.0,
                    "hours_held": 25.0,
                    "opened_ms": t0,
                    "cum_funding_usd": 1.0,
                    "cum_cost_usd": 0.5,
                    "mtm_value_usd": 1.2,
                    "underwater_roe_streak": 2,
                }
            },
            "floating_ewma_by_market": {"128": {"val": 9.0, "samples": 12, "ts_ms": t_now - 3_600_000}},
        },
    )
    snap = {
        "observed_at_ms": t_now,
        "markets": [
            {
                "market_id": "128",
                "name": "HYPE-HL-YU",
                "symbol": "HYPE",
                "underlying": "HYPE",
                "is_actionable": True,
                "days_to_maturity": 23.95,
                "floating_apr_pct": 9.0,
                "ewma_72h_floating_apr_pct": 9.0,
                "mark_apr_pct": 8.38,
                "best_bid_apr_pct": 8.30,
                "best_ask_apr_pct": 8.45,
            }
        ],
    }
    cfg_exit = bp.BorosPaperConfig(
        hold_to_maturity=True,
        min_hold_hours_before_exit=48.0,
        exit_confirm_ticks=3,
        use_term_ewma_exit_reference=True,
        enable_underwater_legacy_exit=True,
        underwater_legacy_exit_gap_apr_pct=3.0,
        underwater_exit_cost_mult=1.5,
        underwater_require_nonpositive_edge=False,
        scale_boros_fee_by_ttm=True,
        include_perp_hedge_cost=False,
        use_limit_exit_order=True,
        reserve_tier0_apr_pct=11.21,
    )
    res = bp.run_boros_paper_tick(
        state_dir=state_dir,
        cfg=cfg_exit,
        snapshot=snap,
        now_ms=t_now,
        exit_only=True,
    )
    assert "128" not in (res["state"].get("positions") or {})
    close_tr = [t for t in res.get("trades") or [] if t.get("action") == "CLOSE"]
    assert len(close_tr) == 1
    assert str(close_tr[0].get("reason") or "").startswith("underwater_roe_below_tier0(")
