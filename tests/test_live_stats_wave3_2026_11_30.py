from __future__ import annotations

import json
from pathlib import Path

from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import hl_hip3_paper as hp
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import scheduler as sched
from hl_quant.api import app as api_app


def test_artifact_sla_matches_4h_jobs() -> None:
    assert api_app.ARTIFACT_SLA_MINUTES["hlp_hedge"] >= 300
    assert api_app.ARTIFACT_SLA_MINUTES["cex_dex_paper"] >= 300


def test_mm_paper_queue_scales_adverse_selection_by_dt(tmp_path: Path) -> None:
    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True)
    (cal_dir / "calibration.json").write_text(
        json.dumps(
            {
                "BTC": {
                    "calibration_ok": True,
                    "adverse_term_bps": 2.65,
                    "implied_min_half_spread_bps": 4.15,
                }
            }
        ),
        encoding="utf-8",
    )
    t0 = 1_796_000_000_000
    snap1 = {"BTC": ([(99_995.0, 2.0)], [(100_005.0, 2.0)])}
    snap2 = {"BTC": ([(100_195.0, 2.0)], [(100_205.0, 2.0)])}  # +20 bps move

    # Run A: 30s interval (dt_s == horizon_s) -> unattenuated adverse cost
    dir_fast = tmp_path / "fast"
    (dir_fast / "hl_mm_calibration").mkdir(parents=True)
    (dir_fast / "hl_mm_calibration" / "calibration.json").write_text(
        (cal_dir / "calibration.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    mm.run_mm_paper_queue_tick(dir_fast, coins=("BTC",), snapshots=snap1, now_ms=t0)
    res_fast = mm.run_mm_paper_queue_tick(dir_fast, coins=("BTC",), snapshots=snap2, now_ms=t0 + 30_000)

    # Run B: 900s (15m) interval -> scaled by sqrt(30/900), so markout is much less negative
    dir_slow = tmp_path / "slow"
    (dir_slow / "hl_mm_calibration").mkdir(parents=True)
    (dir_slow / "hl_mm_calibration" / "calibration.json").write_text(
        (cal_dir / "calibration.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    mm.run_mm_paper_queue_tick(dir_slow, coins=("BTC",), snapshots=snap1, now_ms=t0)
    res_slow = mm.run_mm_paper_queue_tick(dir_slow, coins=("BTC",), snapshots=snap2, now_ms=t0 + 900_000)

    assert res_slow["summaries"]["BTC"]["vw_markout_5s_bps"] > res_fast["summaries"]["BTC"]["vw_markout_5s_bps"]
    assert res_fast["summaries"]["BTC"]["vw_markout_5s_bps"] < 0.0

    # Run C: skipped coin tick at t0+870s (while ETH updates doc observed_at_ms), then BTC recovers at t0+900s
    dir_skip = tmp_path / "skip"
    (dir_skip / "hl_mm_calibration").mkdir(parents=True)
    (dir_skip / "hl_mm_calibration" / "calibration.json").write_text(
        (cal_dir / "calibration.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    mm.run_mm_paper_queue_tick(dir_skip, coins=("BTC", "ETH"), snapshots={"BTC": snap1["BTC"], "ETH": snap1["BTC"]}, now_ms=t0)
    mm.run_mm_paper_queue_tick(dir_skip, coins=("BTC", "ETH"), snapshots={"ETH": snap1["BTC"]}, now_ms=t0 + 870_000)
    res_skip = mm.run_mm_paper_queue_tick(dir_skip, coins=("BTC", "ETH"), snapshots={"BTC": snap2["BTC"], "ETH": snap1["BTC"]}, now_ms=t0 + 900_000)
    assert res_skip["summaries"]["BTC"]["vw_markout_5s_bps"] == res_slow["summaries"]["BTC"]["vw_markout_5s_bps"]


def test_hip3_paper_blocks_new_entries_during_us_overnight(tmp_path: Path) -> None:
    t_overnight = 1_796_000_000_000  # 2026-11-30 00:53 UTC -> US_OVERNIGHT
    assert hip3.classify_ny_tradfi_session(t_overnight) in ("US_OVERNIGHT", "US_WEEKEND")
    mkts = [
        hip3.Hip3BuilderMarket(
            dex="xyz",
            dex_full_name="XYZ",
            full_symbol="xyz:NVDA",
            base_symbol="NVDA",
            mark_px=140.0,
            oracle_px=140.0,
            basis_vs_oracle_bps=0.0,
            funding_rate_h=0.0004,
            funding_apr_pct=350.4,
            day_vol_usd=20_000_000.0,
            oi_usd=10_000_000.0,
            only_isolated=False,
            max_leverage=10,
            growth_mode=True,
            est_taker_fee_bps=0.9,
            est_maker_fee_bps=0.3,
        ),
        hip3.Hip3BuilderMarket(
            dex="flx",
            dex_full_name="FLX",
            full_symbol="flx:NVDA",
            base_symbol="NVDA",
            mark_px=139.9,
            oracle_px=140.0,
            basis_vs_oracle_bps=-7.14,
            funding_rate_h=0.0,
            funding_apr_pct=0.0,
            day_vol_usd=20_000_000.0,
            oi_usd=10_000_000.0,
            only_isolated=False,
            max_leverage=10,
            growth_mode=True,
            est_taker_fee_bps=0.9,
            est_maker_fee_bps=0.3,
        ),
    ]
    book = lambda sym: ([(140.0, 1000.0)], [(140.01, 1000.0)]) if sym.startswith("xyz:") else ([(139.89, 1000.0)], [(139.90, 1000.0)])
    res = hp.run_hip3_paper_tick(
        state_dir=tmp_path,
        cfg=hp.Hip3PaperConfig(min_clean_streak=1, block_off_hours_entries=True),
        now_ms=t_overnight,
        markets=mkts,
        book_fetcher=book,
    )
    assert res["state"]["positions"] == {}


def test_scheduler_attribution_uses_xs_funding_shock_paper_dir_by_default(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("HL_TESTNET_SIGNAL_SOURCE", raising=False)
    jobs = {j.name: j for j in sched.build_job_specs()}
    cmd = jobs["testnet_attribution"].build_command(tmp_path, tmp_path / "data", False)
    idx = cmd.index("--paper-dir")
    assert cmd[idx + 1].endswith("paper/hl_xs_funding_shock_paper")

    monkeypatch.setenv("HL_TESTNET_SIGNAL_SOURCE", "stat_arb")
    jobs_sa = {j.name: j for j in sched.build_job_specs()}
    cmd_sa = jobs_sa["testnet_attribution"].build_command(tmp_path, tmp_path / "data", False)
    idx_sa = cmd_sa.index("--paper-dir")
    assert cmd_sa[idx_sa + 1].endswith("paper/hl_stat_arb_paper")
