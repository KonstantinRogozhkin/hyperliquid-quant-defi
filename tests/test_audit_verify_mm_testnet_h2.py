from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from hl_quant import hl_lob_tkan as tkan
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_onchain_event_alpha as onchain
from hl_quant import hl_testnet_executor as ex
from hl_quant import scheduler
from hl_quant.apps.testnet_executor import plan as exec_plan
from hl_quant.apps.mm_paper import tick as mm_paper_tick_app
from scripts.analytics import run_hl_mm_paper_tick as mm_cli
from scripts.analytics import run_hl_testnet_executor as exec_cli


def test_tkan_monitor_cold_start_scale_defaults_to_zero() -> None:
    mon = tkan.RollingAlphaDecayMonitor(min_samples=20)
    assert mon.cold_start_scale == 0.0
    for _ in range(5):
        mon.update(0.5, 0.5)
    snap = mon.snapshot()
    assert snap.samples == 5
    assert snap.confidence_scale == 0.0

    restored = tkan.RollingAlphaDecayMonitor.from_dict({"window_size": 50, "min_samples": 10, "pairs": [[0.2, 0.1]]})
    assert restored.cold_start_scale == 0.0
    assert restored.snapshot().confidence_scale == 0.0


def test_mm_retarget_coins_excludes_sp500_and_respects_calibrated_floor() -> None:
    assert "xyz:SP500" not in mm.DEFAULT_MM_RETARGET_COINS
    assert "SP500" in mm._DEFAULT_COMPRESSED_HIP3_INDICES

    book = mm.L2BookSnapshot(
        coin="xyz:NVDA",
        observed_ms=1_000_000,
        best_bid=99.90,
        best_ask=100.10,
        bid_sz1=50.0,
        ask_sz1=50.0,
        imbalance5=0.0,
        mid_px=100.0,
        microprice=100.0,
        book_spread_bps=20.0,
    )
    spec = mm.AssetSpec(coin="xyz:NVDA", sz_decimals=2, max_leverage=20, growth_mode=True)
    params = mm.ASParams.mm_v31_hip3_growth(require_fresh_calibration=False, min_book_spread_bps=2.5)
    cal_floor_bps = 6.0
    decision = mm.compute_as_quotes(
        book=book,
        spec=spec,
        inventory_sz=0.2,
        sigma_tau_bps=2.0,
        params=params,
        tkan_tilt_bps=4.0,
        calibrated_min_half_spread_bps=cal_floor_bps,
    )
    assert decision.halt_reason is None
    assert decision.bid_px is not None and decision.ask_px is not None
    bid_dist_bps = (book.mid_px - decision.bid_px) / book.mid_px * 10_000.0
    ask_dist_bps = (decision.ask_px - book.mid_px) / book.mid_px * 10_000.0
    assert bid_dist_bps >= cal_floor_bps - 1e-6
    assert ask_dist_bps >= cal_floor_bps - 1e-6


def test_load_h2_liq_wall_biases_filters_under_8pct(tmp_path: Path) -> None:
    ev_dir = tmp_path / "hl_onchain_events"
    ev_dir.mkdir(parents=True)
    snapshot = {
        "ts_ms": 1_796_000_000_000,
        "h2_events": [
            {
                "coin": "ETH",
                "nearest_wall_pct": 2.0,
                "cascade_bias": "downside_cascade",
                "long_0_5_usd": 5_000_000.0,
                "short_0_5_usd": 500_000.0,
                "alert": True,
            },
            {
                "coin": "SOL",
                "nearest_wall_pct": 6.0,
                "cascade_bias": "upside_squeeze",
                "long_0_5_usd": 100_000.0,
                "short_0_5_usd": 2_000_000.0,
                "alert": False,
            },
            {
                "coin": "BTC",
                "nearest_wall_pct": 9.5,
                "cascade_bias": "downside_cascade",
                "long_0_5_usd": 10_000_000.0,
                "short_0_5_usd": 0.0,
                "alert": True,
            },
        ]
    }
    (ev_dir / "latest_snapshot.json").write_text(json.dumps(snapshot), encoding="utf-8")
    biases = onchain.load_h2_liq_wall_biases(tmp_path, now_ms=1_796_000_060_000)
    assert "ETH" in biases and biases["ETH"] < -0.5
    assert "SOL" in biases and 0.25 <= biases["SOL"] <= 0.5
    assert "BTC" not in biases


def test_mm_runner_wires_v31_preset_and_h2_biases(tmp_path: Path) -> None:
    ev_dir = tmp_path / "hl_onchain_events"
    ev_dir.mkdir(parents=True)
    (ev_dir / "latest_snapshot.json").write_text(
        json.dumps(
            {
                "ts_ms": int(time.time() * 1000),
                "h2_events": [
                    {
                        "coin": "xyz:NVDA",
                        "nearest_wall_pct": 2.0,
                        "cascade_bias": "downside_cascade",
                        "long_0_5_usd": 3_000_000.0,
                        "short_0_5_usd": 100_000.0,
                        "alert": True,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    captured: dict[str, object] = {}

    def _fake_tick(*args, **kwargs):
        captured["params"] = kwargs["params"]
        captured["liq_cascade_biases"] = kwargs["liq_cascade_biases"]
        return {"equity_usd": 1000.0, "summaries": {"xyz:NVDA": {}}}

    runner = CliRunner()
    with (
        patch.object(mm_paper_tick_app, "warm_up_tkan_micro_burst", return_value=0),
        patch.object(mm_paper_tick_app, "fetch_cex_bbo_mids", return_value={}),
        patch.object(mm_paper_tick_app, "_fetch_hip3_markets_safe", return_value=[]),
        patch.object(mm_paper_tick_app, "fetch_hip3_lead_reference_mids", return_value={}),
        patch.object(mm_paper_tick_app, "fetch_mm_funding_apr_by_coin", return_value={}),
        patch.object(mm_cli.mm, "fetch_deribit_btc_dvol", return_value=(None, None)),
        patch.object(mm_cli.mm, "run_mm_paper_queue_tick", side_effect=_fake_tick),
    ):
        res = runner.invoke(
            mm_cli.app,
            ["--data-root", str(tmp_path), "--coins", "xyz:NVDA", "--refresh-cycles", "1"],
        )
    assert res.exit_code == 0, res.output
    params = captured["params"]
    assert isinstance(params, mm.ASParams)
    assert params.require_book_half_spread_ge_calibrated is True
    assert params.gamma == 0.08
    assert params.horizon_sec == 5.0
    assert params.us_open_toxicity_mult == 1.8
    assert params.normal_vol_toxicity_mult == 1.8
    assert params.high_vol_toxicity_mult == 1.8
    assert params.pause_on_high_vol is True
    assert captured["liq_cascade_biases"]["xyz:NVDA"] == -0.75


def test_testnet_mid_shift_early_ioc_trigger() -> None:
    assert ex.TESTNET_API_URL == "https://api.hyperliquid-testnet.xyz"
    adapter = MagicMock()
    adapter.cancel_all_open_orders.return_value = [{"status": "ok"}]
    adapter.place_ioc_order.return_value = {"status": "ok", "filled": True}
    meta = {
        "ETH": ex.AssetSpec(coin="ETH", sz_decimals=3, max_leverage=20),
        "SOL": ex.AssetSpec(coin="SOL", sz_decimals=2, max_leverage=20),
    }
    acct_unhedged = ex.AccountSnapshot(
        equity_usd=1000.0,
        free_margin_usd=800.0,
        positions_sz={"ETH": 0.1},
        position_notional_usd={"ETH": 300.0},
        open_orders=[{"coin": "SOL", "oid": 123}],
        observed_at_ms=1_000_000,
    )
    bbo_calls = {"n": 0}

    def _fetch_bbo(_coins: list[str]):
        bbo_calls["n"] += 1
        if bbo_calls["n"] == 1:
            return {"ETH": (2999.0, 3001.0, 1000), "SOL": (100.0, 100.1, 1000)}
        # Mid shifted by +10 bps on SOL (>= 4.0 bps trigger)
        return {"ETH": (2999.0, 3001.0, 1000), "SOL": (100.10, 100.20, 1000)}

    t_vals = iter([0.0, 0.1, 0.2, 0.3])
    res = ex.reconcile_unhedged_leg_imbalance(
        adapter,
        meta,
        {"ETH": 0.3, "SOL": -0.3},
        fetch_account_fn=lambda: acct_unhedged,
        fetch_bbo_fn=_fetch_bbo,
        limits=ex.RiskLimits(max_entry_spread_bps=25.0),
        leg_chase_timeout_s=20.0,
        leg_chase_mid_shift_bps=4.0,
        poll_interval_s=1.0,
        sleep_fn=lambda _s: None,
        monotonic_fn=lambda: next(t_vals, 0.5),
    )
    assert res["status"] in {"ioc_chased", "reconciled", "partial_unwind"} or adapter.place_ioc_order.called
    assert adapter.cancel_all_open_orders.called
    assert adapter.place_ioc_order.called


def test_testnet_orders_less_liquid_leg_first() -> None:
    adapter = ex.DryRunAdapter()
    meta = {
        "BTC": ex.AssetSpec(coin="BTC", sz_decimals=4, max_leverage=20),
        "WIF": ex.AssetSpec(coin="WIF", sz_decimals=0, max_leverage=10),
    }
    acct = ex.AccountSnapshot(
        equity_usd=1000.0,
        free_margin_usd=1000.0,
        positions_sz={},
        position_notional_usd={},
        open_orders=[],
        observed_at_ms=1_000_000,
    )
    bbo = {
        "BTC": (99990.0, 100010.0, 1_000_000),
        "WIF": (1.999, 2.001, 1_000_000),
    }
    depth = {
        "BTC": (500_000.0, 500_000.0),
        "WIF": (15_000.0, 15_000.0),
    }
    res = ex.execute_rebalance_cycle(
        acct,
        {"BTC": 0.25, "WIF": -0.25},
        meta,
        bbo,
        adapter,
        limits=ex.RiskLimits(max_entry_spread_bps=20.0, min_entry_top5_depth_usd=1000.0),
        book_depth_usd=depth,
        now_ms=1_000_000,
    )
    assert res["placed_count"] == 2
    coins_order = [o["coin"] for o in adapter.placed]
    assert coins_order == ["WIF", "BTC"]


def test_testnet_runner_defaults_and_scheduler_flags(tmp_path: Path) -> None:
    jobs = {j.name: j for j in scheduler.build_job_specs()}
    boros_cmd = jobs["boros_paper"].build_command(tmp_path, tmp_path / "data", False)
    sa_cmd = jobs["stat_arb_paper"].build_command(tmp_path, tmp_path / "data", False)
    mm_cmd = jobs["mm_paper_queue"].build_command(tmp_path, tmp_path / "data", False)
    t_cmd = jobs["testnet_executor"].build_command(tmp_path, tmp_path / "data", False)
    assert "--use-maker-entry-order" in boros_cmd
    assert "--enable-realistic-alo-slippage" in sa_cmd
    assert "--mm-v31-hip3-growth" in mm_cmd
    assert "--leg-chase-timeout-s" in t_cmd
    idx = t_cmd.index("--leg-chase-timeout-s")
    assert t_cmd[idx + 1] == "20.0"

    # Verify CLI default --leg-chase-timeout-s == 20.0 and enforce_paper_universe_parity/paper_universe wiring
    state_path = tmp_path / "state.json"
    state_path.write_text(json.dumps({"target_weights": {"ETH": 0.2, "BTC": -0.2}}), encoding="utf-8")
    captured: dict[str, object] = {}

    def _fake_exec(*args, **kwargs):
        captured["limits"] = kwargs["limits"]
        captured["paper_universe"] = kwargs["paper_universe"]
        return {"status": "ok", "placed_count": 0, "violations": [], "orders": [], "target_weights": {"ETH": 0.2, "BTC": -0.2}}

    runner = CliRunner()
    meta = {
        "ETH": ex.AssetSpec(coin="ETH", sz_decimals=3, max_leverage=20),
        "BTC": ex.AssetSpec(coin="BTC", sz_decimals=4, max_leverage=20),
    }
    acct = ex.AccountSnapshot(
        equity_usd=1000.0,
        free_margin_usd=1000.0,
        positions_sz={},
        position_notional_usd={},
        open_orders=[],
        observed_at_ms=1_000_000,
    )
    bbo = {"ETH": (2999.0, 3001.0, 1_000_000), "BTC": (99990.0, 100010.0, 1_000_000)}
    with (
        patch.object(exec_cli, "_load_dotenv", return_value=None),
        patch.object(exec_plan, "_load_targets", return_value={"ETH": 0.2, "BTC": -0.2}),
        patch.object(exec_cli.ex, "fetch_testnet_meta", return_value=meta),
        patch.object(
            exec_cli.ex,
            "fetch_testnet_book_tops_and_depth",
            return_value=(
                {"ETH": (2999.0, 3001.0, 10.0, 10.0), "BTC": (99990.0, 100010.0, 1.0, 1.0)},
                {"ETH": (50_000.0, 50_000.0), "BTC": (50_000.0, 50_000.0)},
            ),
        ),
        patch.object(exec_cli.ex, "two_sided_bbo", return_value=bbo),
        patch.object(exec_cli.ex, "fetch_testnet_funding_apr", return_value={}),
        patch.object(exec_cli.risk, "fetch_testnet_asset_ctxs", return_value={}),
        patch.object(exec_cli.ex, "fetch_testnet_account", return_value=acct),
        patch.object(exec_cli.pta, "fetch_all_user_ledger_updates", return_value=[]),
        patch.object(exec_cli.ex, "execute_rebalance_cycle", side_effect=_fake_exec),
    ):
        res = runner.invoke(
            exec_cli.app,
            [
                "--signal-source",
                "metamodel",
                "--state-json",
                str(state_path),
                "--hwm-state",
                str(tmp_path / "hwm.json"),
                "--allow-coins",
                "ALL",
            ],
        )
    assert res.exit_code == 0, res.output
    assert captured["limits"].enforce_paper_universe_parity is True
    assert captured["paper_universe"] == ["BTC", "ETH"]


def test_h2_balanced_alert_stays_neutral(tmp_path: Path) -> None:
    snap_dir = tmp_path / "hl_onchain_events"
    snap_dir.mkdir(parents=True, exist_ok=True)
    (snap_dir / "latest_snapshot.json").write_text(
        json.dumps(
            {
                "ts_ms": 1_796_000_000_000,
                "h2_events": [
                    {
                        "coin": "BTC",
                        "nearest_wall_pct": 2.0,
                        "cascade_bias": "balanced",
                        "long_0_5_usd": 1_000_000.0,
                        "short_0_5_usd": 1_000_000.0,
                        "alert": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    biases = onchain.load_h2_liq_wall_biases(tmp_path, now_ms=1_796_000_060_000)
    assert biases == {}


def test_h2_stale_snapshot_is_rejected(tmp_path: Path) -> None:
    snap_dir = tmp_path / "hl_onchain_events"
    snap_dir.mkdir(parents=True, exist_ok=True)
    (snap_dir / "latest_snapshot.json").write_text(
        json.dumps(
            {
                "ts_ms": 1,
                "h2_events": [
                    {
                        "coin": "ETH",
                        "nearest_wall_pct": 2.0,
                        "cascade_bias": "downside_cascade",
                        "long_0_5_usd": 5_000_000.0,
                        "short_0_5_usd": 500_000.0,
                        "alert": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert onchain.load_h2_liq_wall_biases(tmp_path, now_ms=1_796_000_000_000) == {}
