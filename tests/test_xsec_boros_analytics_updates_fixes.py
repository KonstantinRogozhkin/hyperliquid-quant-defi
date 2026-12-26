"""Focused regression tests for XSec, Listing Short, Boros, Counterfactual, Analytics, Strategy Updates & HyperEVM fixes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
from typing import Any

import httpx
import pandas as pd
import pytest

from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_boros_fixed_funding as bf
from hl_quant import hl_counterfactual as cf
from hl_quant import hl_hyperevm_defi as evm
from hl_quant import hl_listing_short_paper as lsp
from hl_quant import hl_strategy_updates as su
from hl_quant import hl_xsec_alpha_paper as xs


# ---------------------------------------------------------------------------
# 1. hl_xsec_alpha_paper.py (H7, H8, M5, L2)
# ---------------------------------------------------------------------------


def _make_xsec_plan_and_apply(
    state_dir: Path,
    *,
    ts_ms: int,
    cfg: xs.XSecAlphaConfig,
    state: dict[str, Any],
    positions: dict[str, dict[str, Any]],
    ctxs: dict[str, dict[str, Any]],
    exec_planned_targets: dict[str, float] | None,
    exec_valid_coins: list[str],
    did_rebalance: bool = True,
    tick_price_pnl: float = 0.0,
    tick_funding_pnl: float = 0.0,
) -> dict[str, Any]:
    plan = {
        "skipped": False,
        "ts_ms": ts_ms,
        "state_dir": state_dir,
        "state_path": state_dir / "state.json",
        "ticks_path": state_dir / "ticks.parquet",
        "trades_path": state_dir / "trades.parquet",
        "cfg": cfg,
        "state": state,
        "positions": positions,
        "ctxs": ctxs,
        "sig_meta": {"betas": {"ETH": 1.0, "SOL": 1.1}, "alpha_bps_by_coin": {"ETH": 12.0, "SOL": -12.0}},
        "fresh_betas": {"ETH": 1.0, "SOL": 1.1},
        "exec_planned_targets": exec_planned_targets,
        "exec_valid_coins": exec_valid_coins,
        "did_rebalance": did_rebalance,
        "did_drift_recenter": False,
        "dd_cur": 0.0,
        "dt_hours": 1.0,
        "prev_equity": float(state.get("equity_usd", cfg.starting_capital_usd)),
        "prev_swept": 0.0,
        "prev_last_idle_ms": ts_ms - 3_600_000,
        "eff_idle_apr_pct": 0.0,
        "tick_price_pnl": tick_price_pnl,
        "tick_funding_pnl": tick_funding_pnl,
        "tick_idle_yield_usd": 0.0,
        "tick_costs": 0.0,
        "rebal_turnover_usd": 0.0,
        "trade_rows": [],
        "closed_returns_bps": [],
        "nav_guard_triggered": False,
        "build_sha": "testsha",
        "cfg_hash": "testhash",
        "stopped_coins": {},
        "btc_px_now": 100_000.0,
        "intents": [],
    }
    return xs.apply_xsec_alpha_fills(plan)


def test_xsec_alpha_mae_mfe_utc_dates_timelines_and_partial_close(tmp_path: Path) -> None:
    state_dir = tmp_path / "hl_xsec_alpha_paper"
    state_dir.mkdir(parents=True)
    cfg = xs.XSecAlphaConfig(starting_capital_usd=100_000.0)
    t0 = 1_796_000_000_000  # clean UTC timestamp
    ctxs = {
        "BTC": {"mark_px": 100_000.0, "impact_spread_bps": 1.0},
        "ETH": {"mark_px": 3_000.0, "impact_spread_bps": 2.0},
        "SOL": {"mark_px": 150.0, "impact_spread_bps": 2.0},
    }
    state = {
        "starting_capital_usd": 100_000.0,
        "equity_usd": 100_000.0,
        "hwm_equity_usd": 100_000.0,
        "positions": {},
    }

    # Tick 1: OPEN ETH (+10k) and SOL (-10k)
    r1 = _make_xsec_plan_and_apply(
        state_dir,
        ts_ms=t0,
        cfg=cfg,
        state=state,
        positions={},
        ctxs=ctxs,
        exec_planned_targets={"ETH": 10_000.0, "SOL": -10_000.0},
        exec_valid_coins=["ETH", "SOL"],
    )
    eth_pos = r1["state"]["positions"]["ETH"]
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2} UTC", eth_pos["opened_at_utc"])
    assert len(eth_pos["timeline_snapshots"]) == 1
    assert eth_pos["timeline_snapshots"][0]["event"] == "open"

    # Tick 2 (+1h): Hold and update MAE/MFE, stamp hourly timeline snapshot
    t1 = t0 + 3_600_000
    eth_pos["mae_bps"] = -42.5
    eth_pos["mfe_bps"] = 85.25
    eth_pos["cum_price_pnl_usd"] = 50.0
    eth_pos["net_pnl_usd"] = 45.0
    r2 = _make_xsec_plan_and_apply(
        state_dir,
        ts_ms=t1,
        cfg=cfg,
        state=r1["state"],
        positions=r1["state"]["positions"],
        ctxs=ctxs,
        exec_planned_targets=None,
        exec_valid_coins=[],
        did_rebalance=False,
    )
    eth_pos2 = r2["state"]["positions"]["ETH"]
    assert len(eth_pos2["timeline_snapshots"]) == 2
    assert eth_pos2["timeline_snapshots"][0]["event"] == "open"
    assert eth_pos2["timeline_snapshots"][1]["t_plus_h"] == pytest.approx(1.0)

    # Tick 3 (+2h): Partial trim on ETH (10k -> 6k) and add on SOL (-10k -> -12k)
    t2 = t0 + 2 * 3_600_000
    r3 = _make_xsec_plan_and_apply(
        state_dir,
        ts_ms=t2,
        cfg=cfg,
        state=r2["state"],
        positions=r2["state"]["positions"],
        ctxs=ctxs,
        exec_planned_targets={"ETH": 6_000.0, "SOL": -12_000.0},
        exec_valid_coins=["ETH", "SOL"],
    )
    eth_trim = next(tr for tr in r3["trades"] if tr["coin"] == "ETH")
    sol_add = next(tr for tr in r3["trades"] if tr["coin"] == "SOL")
    assert eth_trim["action"] == "PARTIAL_CLOSE"
    assert eth_trim["is_trim"] is True
    assert eth_trim["observed_at_utc"].endswith(" UTC")
    assert sol_add["action"] == "REBALANCE"
    assert sol_add["is_trim"] is False

    # Tick 4 (+3h): Close ETH completely
    t3 = t0 + 3 * 3_600_000
    r4 = _make_xsec_plan_and_apply(
        state_dir,
        ts_ms=t3,
        cfg=cfg,
        state=r3["state"],
        positions=r3["state"]["positions"],
        ctxs=ctxs,
        exec_planned_targets={"ETH": 0.0, "SOL": -12_000.0},
        exec_valid_coins=["ETH", "SOL"],
    )
    eth_close = next(tr for tr in r4["trades"] if tr["coin"] == "ETH" and tr["action"] == "CLOSE")
    assert eth_close["mae_bps"] == pytest.approx(-42.5)
    assert eth_close["mfe_bps"] == pytest.approx(85.25)
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2} UTC", eth_close["observed_at_utc"])

    # trades.parquet contains unified UTC dates, PARTIAL_CLOSE, and CLOSE mae/mfe
    tr_df = pd.read_parquet(state_dir / "trades.parquet")
    assert all(re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2} UTC", str(v)) for v in tr_df["observed_at_utc"].tolist())
    assert "PARTIAL_CLOSE" in tr_df["action"].tolist()
    close_rows = tr_df[(tr_df["coin"] == "ETH") & (tr_df["action"] == "CLOSE")]
    assert len(close_rows) == 1
    assert float(close_rows["mae_bps"].iloc[0]) == pytest.approx(-42.5)
    assert float(close_rows["mfe_bps"].iloc[0]) == pytest.approx(85.25)

    # trade_timelines.json has open + hourly snapshots + exit
    tl_doc = json.loads((state_dir / "trade_timelines.json").read_text(encoding="utf-8"))
    assert tl_doc["trades"]
    eth_tl = next(iter(tl_doc["trades"].values()))
    snaps = eth_tl["snapshots"]
    assert len(snaps) >= 4
    assert snaps[0].get("event") == "open"
    assert str(snaps[-1].get("event") or "").startswith("exit:")


# ---------------------------------------------------------------------------
# 2. hl_listing_short_paper.py (H8, L2)
# ---------------------------------------------------------------------------


def test_listing_short_writes_open_row_and_timelines(tmp_path: Path) -> None:
    day = lsp.DAY_MS
    hour = lsp.HOUR_MS
    t0 = 1_785_000_000_000 - (1_785_000_000_000 % day)

    universe = [{"name": "BTC"}, {"name": "ETH"}]
    marks = {"BTC": 50_000.0, "ETH": 2_000.0}
    daily: dict[str, list[dict[str, Any]]] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        t = body["type"]
        if t == "metaAndAssetCtxs":
            return httpx.Response(
                200,
                json=[{"universe": universe}, [{"markPx": str(marks.get(a["name"], 0.0)), "funding": "0"} for a in universe]],
            )
        if t == "candleSnapshot":
            return httpx.Response(200, json=daily.get(body["req"]["coin"], []))
        if t == "fundingHistory":
            return httpx.Response(200, json=[])
        return httpx.Response(400)

    cfg = lsp.ListingShortConfig(starting_capital_usd=100_000.0, use_intrahour_high_stop=False)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=t0 - day)
        universe.append({"name": "NEWX"})
        marks["NEWX"] = 2.0
        daily["NEWX"] = [
            {"t": t0, "T": t0 + day - 1, "o": "2", "h": "2", "l": "2", "c": "2", "v": "8000000"},
            {"t": t0 + day, "T": t0 + 2 * day - 1, "o": "2", "h": "2", "l": "2", "c": "2", "v": "8000000"},
        ]
        lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=t0 + hour)

        entry_ms = t0 + 2 * day + hour
        r_open = lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=entry_ms)
        assert r_open["summary"]["open_positions"] == 1
        assert r_open["closed_trades"] == []

        st_open = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
        snaps_open = st_open["positions"]["NEWX"]["timeline_snapshots"]
        assert len(snaps_open) == 1
        assert snaps_open[0]["event"] == "open"

        # Intermediate hourly tick
        marks["NEWX"] = 1.8
        lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=entry_ms + 2 * hour)
        st_mid = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
        assert len(st_mid["positions"]["NEWX"]["timeline_snapshots"]) == 2

        # Hold-expiry close
        marks["NEWX"] = 1.4
        r_close = lsp.run_listing_short_paper_tick(client, state_dir=tmp_path, cfg=cfg, now_ms=entry_ms + 31 * day)
        assert len(r_close["closed_trades"]) == 1

    tr_df = pd.read_parquet(tmp_path / "trades.parquet")
    actions = tr_df["action"].tolist()
    assert actions == ["OPEN", "CLOSE_SHORT"]
    open_row = tr_df.iloc[0]
    assert float(open_row["entry_fee_usd"]) > 0.0
    assert float(open_row["cost_usd"]) == pytest.approx(float(open_row["entry_fee_usd"]))
    assert str(open_row["observed_at_utc"]).endswith(" UTC")

    tl_doc = json.loads((tmp_path / "trade_timelines.json").read_text(encoding="utf-8"))
    assert len(tl_doc["trades"]) == 1
    tl_snaps = next(iter(tl_doc["trades"].values()))["snapshots"]
    assert len(tl_snaps) == 3
    assert tl_snaps[0]["event"] == "open"
    assert tl_snaps[-1]["event"] == "exit:hold_expiry"


# ---------------------------------------------------------------------------
# 3. hl_analytics_risk.py (H9, H10, H13, M5, L2)
# ---------------------------------------------------------------------------


def test_analytics_window_slicing_rebasing_and_window_applied(tmp_path: Path) -> None:
    # The payload reads the UTC clock. A tick at noon would be in the future on morning runs.
    now_dt = datetime.now(tz=timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True)
    (sp_dir / "state.json").write_text(json.dumps({"starting_capital_usd": 100_000.0, "equity_usd": 115_000.0}), encoding="utf-8")

    # 15 consecutive daily ticks ending today
    rows = []
    for i in range(15):
        dt = now_dt - timedelta(days=14 - i)
        rows.append({"tick_ms": int(dt.timestamp() * 1000), "equity_usd": 100_000.0 * (1.01 ** (i + 1))})
    pd.DataFrame(rows).to_parquet(sp_dir / "ticks.parquet", index=False)

    deploy_dt = now_dt - timedelta(days=4)
    deploy_iso = deploy_dt.isoformat()

    p_itd = ar.build_desk_analytics_payload(tmp_path, window="itd", built_at=deploy_iso)
    assert p_itd["window"] == "itd"
    assert p_itd["window_applied"] is True
    assert len(p_itd["curves"]["spot_perp"]["dates"]) == 16  # 15 days + inception anchor

    p_dep = ar.build_desk_analytics_payload(tmp_path, window="since_deploy", built_at=deploy_iso)
    assert p_dep["window"] == "since_deploy"
    assert p_dep["window_applied"] is True
    dep_curve = p_dep["curves"]["spot_perp"]
    assert dep_curve["dates"][0] >= deploy_dt.strftime("%Y-%m-%d")
    assert len(dep_curve["dates"]) == 5
    assert dep_curve["gross_shares"][0] == pytest.approx(1.0)
    assert dep_curve["net_shares"][0] == pytest.approx(1.0)
    assert dep_curve["gross_shares"][-1] > 1.0
    # metrics_by_window remains preserved on leaderboard
    lb_sp = next(r for r in p_dep["leaderboard"] if r["id"] == "spot_perp")
    assert set(lb_sp["metrics_by_window"].keys()) == {"itd", "7d", "24h", "since_deploy"}

    p_7d = ar.build_desk_analytics_payload(tmp_path, window="7d")
    assert p_7d["window"] == "7d"
    assert p_7d["window_applied"] is True
    c_7d = p_7d["curves"]["spot_perp"]
    assert 7 <= len(c_7d["dates"]) <= 8
    assert c_7d["gross_shares"][0] == pytest.approx(1.0)

    p_24h = ar.build_desk_analytics_payload(tmp_path, window="24h")
    assert p_24h["window"] == "24h"
    assert p_24h["window_applied"] is True
    c_24h = p_24h["curves"]["spot_perp"]
    assert 1 <= len(c_24h["dates"]) <= 2
    assert c_24h["gross_shares"][0] == pytest.approx(1.0)


def test_analytics_autopilot_pnl_bridge_yield_and_non_funding_mtm(tmp_path: Path) -> None:
    ap_dir = tmp_path / "hl_autopilot"
    ap_dir.mkdir(parents=True)
    # Gross gain = +1000 (+200 rebal cost => raw_gross_gain = 1200)
    # Idle/reserve yield = 370 (tier0, the 70 of margin recycle included) + 100 (hlp) + 150 (hyperevm_yield_stack) = 620
    # The 80 of yield on margin collateral is in the P&L of the sleeve that posted it (spot_perp).
    # Non-funding MTM = -400 (stat_arb) - 300 (xsec_alpha) + 100 (xs_funding_shock) - 200 (crisis_cta) = -800
    # => gross_funding = 1200 - 620 - (-800) = +1380 (MTM losses do NOT drag down gross_funding!)
    ap_state = {
        "starting_capital_usd": 250_000.0,
        "gross_equity_usd": 251_000.0,
        "net_equity_usd": 250_800.0,
        "cum_rebalance_cost_usd": 200.0,
        "cum_mgmt_fee_usd": 150.0,
        "cum_perf_fee_usd": 50.0,
        "cum_tier0_lending_yield_usd": 370.0,
        "cum_hlp_savings_yield_usd": 100.0,
        "cum_yield_collateral_usd": 80.0,
        "cum_margin_netting_recycle_usd": 70.0,
        "sleeve_cum_pnl_usd": {
            "hyperevm_yield_stack": 150.0,
            "stat_arb_paper": -400.0,
            "xsec_alpha_paper": -300.0,
            "xs_funding_shock_paper": 100.0,
            "crisis_cta": -200.0,
            "spot_perp_paper": 1_380.0,
        },
        "cta_state": {"cum_pnl_usd": -200.0},
    }
    (ap_dir / "state.json").write_text(json.dumps(ap_state), encoding="utf-8")

    bridge = ar._compute_row_pnl_bridge(tmp_path, "autopilot", {"equity_usd": 250_800.0}, tier0_apr=5.0)
    assert bridge["idle_reserve_yield_usd"] == pytest.approx(620.0)
    assert bridge["gross_basis_or_pair_mtm_usd"] == pytest.approx(-800.0)
    assert bridge["gross_funding_usd"] == pytest.approx(1_380.0)
    assert bridge["net_total_pnl_usd"] == pytest.approx(800.0)


def test_analytics_crisis_cta_compounded_curve_not_experimental_and_csv(tmp_path: Path) -> None:
    ap_dir = tmp_path / "hl_autopilot"
    ap_dir.mkdir(parents=True)
    t0 = int(datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    day_ms = 86_400_000
    ap_state = {
        "starting_capital_usd": 250_000.0,
        "gross_equity_usd": 252_000.0,
        "net_equity_usd": 251_900.0,
        "last_tick_ms": t0 + 3 * day_ms,
        "sleeve_allocations_usd": {"crisis_cta": 25_000.0, "hyperevm_yield_stack": 40_000.0},
        "cta_state": {
            "cum_pnl_usd": 240.0,
            "weights": {"BTC": 0.5, "PAXG": -0.2},
            "positions_qty": {"BTC": 0.125, "PAXG": -1.5, "ETH": 0.0},
            "last_closes": {"BTC": 100_000.0, "PAXG": 2_600.0},
            "assets": {
                "BTC": {"mark_px": 100_000.0, "weight": 0.5, "tsmom_zscore": 1.8},
                "PAXG": {"mark_px": 2_600.0, "weight": -0.2, "tsmom_zscore": -1.1},
            },
        },
    }
    (ap_dir / "state.json").write_text(json.dumps(ap_state), encoding="utf-8")
    # Non-linear CTA tick returns: +2.0%, -3.0%, +1.5%, +0.5%
    pd.DataFrame(
        [
            {"tick_ms": t0 + 0 * day_ms, "equity_usd": 250_000.0, "net_equity_usd": 250_000.0, "cta_net_ret_pct": 2.0},
            {"tick_ms": t0 + 1 * day_ms, "equity_usd": 250_500.0, "net_equity_usd": 250_450.0, "cta_net_ret_pct": -3.0},
            {"tick_ms": t0 + 2 * day_ms, "equity_usd": 251_200.0, "net_equity_usd": 251_100.0, "cta_net_ret_pct": 1.5},
            {"tick_ms": t0 + 3 * day_ms, "equity_usd": 252_000.0, "net_equity_usd": 251_900.0, "cta_net_ret_pct": 0.5},
        ]
    ).to_parquet(ap_dir / "ticks.parquet", index=False)

    payload = ar.build_desk_analytics_payload(tmp_path)
    cta_row = next(r for r in payload["leaderboard"] if r["id"] == "crisis_cta")
    assert cta_row["is_experimental"] is False
    assert cta_row["max_dd_gross_pct"] == pytest.approx(3.0, abs=0.05)

    assert "crisis_cta" in payload["curves"]
    cta_curve = payload["curves"]["crisis_cta"]
    assert cta_curve["is_experimental"] is False
    # Anchor 1.0 + 4 compounded days: 1.02, 0.9894, 1.004241, 1.009262
    assert cta_curve["gross_shares"][0] == pytest.approx(1.0)
    assert cta_curve["gross_shares"][1] == pytest.approx(1.02, abs=1e-5)
    assert cta_curve["gross_shares"][2] == pytest.approx(1.02 * 0.97, abs=1e-5)
    assert cta_curve["gross_shares"][-1] == pytest.approx(1.02 * 0.97 * 1.015 * 1.005, abs=1e-5)

    # Venue & Tier labels map hyperevm_yield_stack cleanly (L2)
    venues = {r["label"] for r in payload["risk_exposure"]["venue_concentration"]}
    tiers = {r["label"] for r in payload["risk_exposure"]["asset_tier_concentration"]}
    assert "HyperEVM Yield Stack" in venues
    assert "hyperevm_yield_stack" not in venues
    assert "HyperEVM Yield Stack" in tiers
    assert "hyperevm_yield_stack" not in tiers

    # /strategies/crisis_cta & CSV export are populated (H13)
    detail = su.build_strategy_detail_payload(tmp_path, "crisis_cta")
    assert detail is not None
    assert len(detail["series"]) == 5
    assert detail["mandate"]["fee_structure"]
    pos_coins = {p["coin"] for p in detail["positions"]}
    assert pos_coins == {"BTC", "PAXG"}  # flat ETH excluded
    csv_txt = su.render_strategy_csv(tmp_path, "crisis_cta")
    assert csv_txt is not None and "2026-11-01" in csv_txt and "1.02" in csv_txt

    # Linear fallback when hl_autopilot/ticks.parquet is absent still emits curves["crisis_cta"] & is_experimental=False
    fb_root = tmp_path / "fallback_root"
    (fb_root / "hl_autopilot").mkdir(parents=True)
    (fb_root / "hl_autopilot" / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 250_000.0,
                "last_tick_ms": t0,
                "sleeve_allocations_usd": {"crisis_cta": 11_000.0},
                "cta_state": {"cum_pnl_usd": 1_000.0, "weights": {"BTC": 0.4}},
            }
        ),
        encoding="utf-8",
    )
    fb_payload = ar.build_desk_analytics_payload(fb_root)
    fb_cta = next(r for r in fb_payload["leaderboard"] if r["id"] == "crisis_cta")
    assert fb_cta["is_experimental"] is False
    assert fb_cta["gross_returns"]["all_time"] == pytest.approx(10.0)
    assert "crisis_cta" in fb_payload["curves"]
    assert fb_payload["curves"]["crisis_cta"]["is_experimental"] is False


def test_analytics_live03_streaks_preserved_and_sandbox_zero_alloc(tmp_path: Path) -> None:
    # LIVE-03 contract: day-over-day streaks exclude synthetic Day-0 pre-inception drop,
    # while all-time return and max_dd remain anchored to inception_share=1.0.
    perf = ar.compute_series_performance(
        strategy_id="xsec_alpha_paper",
        name="XSec",
        category="Market Neutral",
        dates=["2026-11-27T12:00:00Z", "2026-11-28T12:00:00Z"],
        gross_shares=[0.94, 0.9447],
        inception_share=1.0,
    )
    assert perf["positive_days_pct"] == pytest.approx(100.0)
    assert perf["longest_loss_streak"] == 0
    assert perf["longest_win_streak"] == 1
    assert (perf["gross_returns"]["all_time"] or 0.0) < 0.0
    assert perf["max_dd_gross_pct"] > 0.0

    # Benchmarks must NOT include inception_share return
    bench_perf = ar.compute_series_performance(
        strategy_id="bench_btc",
        name="BTC",
        category="Benchmark",
        dates=["2026-11-27", "2026-11-28"],
        gross_shares=[0.94, 0.9447],
        is_benchmark=True,
        inception_share=1.0,
    )
    assert bench_perf["positive_days_pct"] == pytest.approx(100.0)

    # Experimental / Sandbox strategies with Autopilot present & unallocated -> allocated_usd=0, utilization_pct=0
    ap_dir = tmp_path / "hl_autopilot"
    ap_dir.mkdir(parents=True)
    (ap_dir / "state.json").write_text(
        json.dumps({"sleeve_allocations_usd": {"spot_perp_paper": 80_000.0}}),
        encoding="utf-8",
    )
    for sid in ("mm_paper_queue", "mm_as", "metamodel", "listing_short_paper", "testnet_alo_live"):
        _, cap = ar.compute_strategy_readiness_and_capacity(
            tmp_path,
            {"id": sid, "equity_usd": 50_000.0, "days_tracked": 5},
        )
        assert cap["allocated_usd"] == 0.0
        assert cap["utilization_pct"] == 0.0

    # Once Autopilot allocates capital to mm_as_sleeve / metamodel_paper / listing_short_paper, reflect it!
    (ap_dir / "state.json").write_text(
        json.dumps(
            {
                "sleeve_allocations_usd": {
                    "mm_as_sleeve": 15_000.0,
                    "metamodel_paper": 25_000.0,
                    "listing_short_paper": 10_000.0,
                }
            }
        ),
        encoding="utf-8",
    )
    for sid, expected_alloc in (
        ("mm_paper_queue", 15_000.0),
        ("mm_as", 15_000.0),
        ("metamodel", 25_000.0),
        ("listing_short_paper", 10_000.0),
    ):
        _, cap = ar.compute_strategy_readiness_and_capacity(
            tmp_path,
            {"id": sid, "equity_usd": 50_000.0, "days_tracked": 5},
        )
        assert cap["allocated_usd"] == pytest.approx(expected_alloc)
        assert cap["utilization_pct"] > 0.0


# ---------------------------------------------------------------------------
# 4. hl_strategy_updates.py (H13)
# ---------------------------------------------------------------------------


def test_strategy_updates_aliases_mandates_and_all_13_trade_sources(tmp_path: Path) -> None:
    assert su.STRATEGY_ID_ALIASES["mm_as"] == "mm_paper_queue"
    assert "Crisis CTA <=2%" in su.STRATEGY_MANDATES["autopilot"]["venue_caps"]
    for req_sid in ("boros_paper", "micro_alpha_paper", "crisis_cta"):
        assert req_sid in su.STRATEGY_MANDATES
        assert su.STRATEGY_MANDATES[req_sid]["fee_structure"]

    # Alias mm_as resolves detail payload cleanly
    mm_dir = tmp_path / "hl_mm_paper_queue"
    mm_dir.mkdir(parents=True)
    (mm_dir / "summary.json").write_text(
        json.dumps({"equity_usd": 10_050.0, "summaries": {"BTC": {"inventory_usd": 200.0}}}),
        encoding="utf-8",
    )
    mm_detail = su.build_strategy_detail_payload(tmp_path, "mm_as")
    assert mm_detail is not None and mm_detail["id"] == "mm_paper_queue"
    assert len(mm_detail["positions"]) == 1

    # boros_paper & micro_alpha_paper positions loaded from state_paths
    bo_dir = tmp_path / "hl_boros_paper"
    bo_dir.mkdir(parents=True)
    (bo_dir / "state.json").write_text(
        json.dumps({"positions": {"m64": {"symbol": "ETH", "notional_usd": 5_000.0}}}),
        encoding="utf-8",
    )
    ma_dir = tmp_path / "hl_micro_alpha_paper"
    ma_dir.mkdir(parents=True)
    (ma_dir / "state.json").write_text(
        json.dumps(
            {
                "positions": {"SOL": {"coin": "SOL", "notional_usd": 2_000.0}},
                "settlement_positions": {"ETH": {"coin": "ETH", "notional_usd": 3_000.0}},
            }
        ),
        encoding="utf-8",
    )
    assert len(su.build_strategy_detail_payload(tmp_path, "boros_paper")["positions"]) == 1  # type: ignore[index]
    assert len(su.build_strategy_detail_payload(tmp_path, "micro_alpha_paper")["positions"]) == 2  # type: ignore[index]

    # All 13 strategies emit trade events into updates feed
    t0 = 1_796_000_000_000
    all_13 = [
        ("spot_perp_paper", "hl_spot_perp_paper"),
        ("cross_dex_paper", "hl_cross_dex_paper"),
        ("cex_dex_paper", "hl_cex_dex_paper"),
        ("stat_arb_paper", "hl_stat_arb_paper"),
        ("hip3_paper", "hl_hip3_paper"),
        ("boros_paper", "hl_boros_paper"),
        ("micro_alpha_paper", "hl_micro_alpha_paper"),
        ("xsec_alpha_paper", "hl_xsec_alpha_paper"),
        ("xs_funding_shock_paper", "hl_xs_funding_shock_paper"),
        ("xs_session_vol_paper", "hl_xs_session_vol_paper"),
        ("xs_clv_pressure_paper", "hl_xs_clv_pressure_paper"),
        ("xs_funding_vr_paper", "hl_xs_funding_vr_paper"),
        ("listing_short_paper", "hl_listing_short_paper"),
    ]
    for idx, (_sid, folder) in enumerate(all_13):
        d = tmp_path / folder
        d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [{"ts_ms": t0 + idx * 1_000, "action": "OPEN", "coin": f"SYM{idx}", "reason": "entry"}]
        ).to_parquet(d / "trades.parquet", index=False)

    feed = su.build_strategy_updates_feed(tmp_path, limit=50)
    seen_sids = {e["strategy_id"] for e in feed if e["category"] == "trade"}
    assert seen_sids == {sid for sid, _ in all_13}


# ---------------------------------------------------------------------------
# 5. hl_boros_fixed_funding.py & hl_counterfactual.py (M5)
# ---------------------------------------------------------------------------


def _mk_boros_market(mid: int, *, venue: str, is_hl: bool, is_spread: bool) -> bf.BorosActiveMarket:
    return bf.BorosActiveMarket(
        market_id=mid,
        symbol=f"ETH-{venue.upper()}",
        name=f"ETH {venue}",
        venue=venue,
        underlying="ETH",
        is_hyperliquid=is_hl,
        is_spread_market=is_spread,
        maturity_ts=1_800_000_000,
        days_to_maturity=20.0,
        best_bid_apr_pct=15.0,
        best_ask_apr_pct=16.0,
        mid_apr_pct=15.5,
        mark_apr_pct=15.5,
        floating_apr_pct=10.0,
        boros_bid_ask_apr_pct=1.0,
        maturity_spread_cost_bps=5.0,
        fixed_minus_float_bid_pct=5.0,
        float_minus_fixed_ask_pct=-6.0,
        notional_oi=500_000.0,
        volume_24h=100_000.0,
        is_actionable=True,
        recommended_action="LOCK_FIXED_BID",
    )


def test_boros_hl_and_spread_count_excludes_solo_cex_and_lighter(monkeypatch: pytest.MonkeyPatch) -> None:
    markets = [
        _mk_boros_market(1, venue="hyperliquid", is_hl=True, is_spread=False),
        _mk_boros_market(2, venue="hyperliquid", is_hl=True, is_spread=False),
        _mk_boros_market(3, venue="spread", is_hl=False, is_spread=True),
        _mk_boros_market(4, venue="lighter", is_hl=False, is_spread=False),
        _mk_boros_market(5, venue="binance", is_hl=False, is_spread=False),
        _mk_boros_market(6, venue="okx", is_hl=False, is_spread=False),
        _mk_boros_market(7, venue="bybit", is_hl=False, is_spread=False),
    ]
    monkeypatch.setattr(bf, "fetch_boros_active_markets", lambda *_a, **_kw: (len(markets), markets))

    snap = bf.run_boros_fixed_funding_scan(
        client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={}))),
        include_lighter_comparison=False,
        include_gate_comparison=False,
        include_funding_ewma=False,
        include_orderbook_vwap=False,
        include_solo_cex_markets=True,
    )
    assert snap.active_markets_count == 7
    assert len(snap.markets) == 7
    assert snap.hl_and_spread_count == 3  # 2 HL + 1 Spread ONLY (excludes 4 solo CEX/Lighter)


def test_counterfactual_preserves_gate_metadata_from_pending_to_matured(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000
    hour = 3_600_000

    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True)
    (sp_dir / "state.json").write_text(
        json.dumps(
            {
                "recent_gate_rejections": [
                    {
                        "ts_ms": t0,
                        "symbol": "ETH",
                        "venue": "hyperliquid",
                        "apr_pct": 28.5,
                        "reason": "l2_slippage",
                        "reason_raw": "l2_slip_gt_5bps",
                        "failed_gates": ["l2_slippage", "payback_gate"],
                        "detail": "slip=7.4bps>5.0bps",
                        "direction": "short_perp",
                        "l2_slip_bps": 7.4,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    # First tick at t0 + 1h -> captured into pending_gates with full gate metadata
    res1 = cf.evaluate_counterfactuals(tmp_path, now_ms=t0 + hour)
    assert res1["pending_gates_count"] == 1
    pend = next(iter(res1["pending_gates"].values()))
    assert pend["reason"] == "l2_slippage"
    assert pend["reason_raw"] == "l2_slip_gt_5bps"
    assert pend["failed_gates"] == ["l2_slippage", "payback_gate"]
    assert pend["detail"] == "slip=7.4bps>5.0bps"
    assert pend["entry_apr_pct"] == pytest.approx(28.5)

    # Feed 24h of live funding rate snapshots across t0+2h .. t0+25h
    snap_dir = tmp_path / "hl_spot_perp_arb"
    snap_dir.mkdir(parents=True)
    for h in (2, 6, 12, 18, 23, 25):
        obs_ms = t0 + h * hour
        (snap_dir / "snapshot.json").write_text(
            json.dumps(
                {
                    "observed_at_ms": obs_ms,
                    "opportunities": [{"symbol": "ETH", "funding_apr_pct": 32.0}],
                }
            ),
            encoding="utf-8",
        )
        res_m = cf.evaluate_counterfactuals(tmp_path, now_ms=obs_ms)

    assert res_m["rejected_gates_count"] == 1
    matured = next(iter(res_m["rejected_gates"].values()))
    assert matured["reason"] == "l2_slippage"
    assert matured["reason_raw"] == "l2_slip_gt_5bps"
    assert matured["failed_gates"] == ["l2_slippage", "payback_gate"]
    assert matured["detail"] == "slip=7.4bps>5.0bps"
    assert matured["entry_apr_pct"] == pytest.approx(28.5)


# ---------------------------------------------------------------------------
# 6. hl_hyperevm_defi.py (L2)
# ---------------------------------------------------------------------------


def _sample_evm_opp() -> evm.EvmPoolArbOpportunity:
    return evm.EvmPoolArbOpportunity(
        dex="HyperSwap V3",
        label="WHYPE/USDC 5bp",
        pool_address="0x1111111111111111111111111111111111111111",
        evm_price=25.50,
        core_ref_price=25.00,
        gross_spread_bps=200.0,
        peg_adjusted_spread_bps=200.0,
        pool_fee_bps=5.0,
        core_fee_bps=4.5,
        stable_leg_fee_bps=0.0,
        net_arb_bps=190.5,
        direction="Buy Core → Sell EVM",
        active_liquidity_raw=10**18,
        virtual_depth_usd=500_000.0,
        slippage_5k_bps=2.0,
        slippage_25k_bps=5.0,
        slippage_100k_bps=15.0,
        net_arb_25k_bps=185.5,
        executable=True,
    )


def test_hyperevm_dual_rpc_latency_thresholds_observation_vs_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    assert evm.DEFAULT_MAX_SPOT_ARB_RPC_LATENCY_MS == 100.0
    assert evm.DEFAULT_MAX_OBSERVATION_RPC_LATENCY_MS == 500.0
    monkeypatch.delenv("HL_HYPEREVM_MAX_ARB_RPC_LATENCY_MS", raising=False)
    monkeypatch.delenv("HL_HYPEREVM_MAX_OBS_RPC_LATENCY_MS", raising=False)

    lat_box = {"ms": 60.0}
    scan_calls = {"count": 0}

    monkeypatch.setattr(
        evm,
        "fetch_hyperevm_chain_health",
        lambda *_a, **_kw: evm.HyperEVMChainHealth(
            chain_id=999,
            block_number=100,
            gas_price_gwei=0.1,
            rpc_latency_ms=lat_box["ms"],
            l1_block_number=200,
            usdt0_per_usdc=1.0,
            usdt0_peg_discount_bps=0.0,
        ),
    )
    monkeypatch.setattr(evm, "fetch_cex_usdc_usdt_equilibrium_bps", lambda *_a, **_kw: (0.0, "mock"))
    monkeypatch.setattr(evm, "fetch_hypercore_markets", lambda *_a, **_kw: ({}, {}))
    monkeypatch.setattr(evm, "fetch_hyperevm_l1_read_precompiles", lambda *_a, **_kw: [])
    monkeypatch.setattr(evm, "compute_spot_perp_basis", lambda *_a, **_kw: [])
    monkeypatch.setattr(evm, "fetch_hl_vault_intelligence", lambda *_a, **_kw: [])
    monkeypatch.setattr(evm, "extract_extreme_funding_markets", lambda *_a, **_kw: [])
    monkeypatch.setattr(evm, "scan_stable_peg_sweep_opportunities", lambda *_a, **_kw: [])

    def _fake_arb(*_a: Any, **_kw: Any) -> list[evm.EvmPoolArbOpportunity]:
        scan_calls["count"] += 1
        return [_sample_evm_opp()]

    monkeypatch.setattr(evm, "scan_hyperevm_vs_hypercore_arb", _fake_arb)

    # 1. Fast RPC (60ms <= 100ms): executable & unblocked
    snap_fast = evm.run_hyperevm_defi_scan()
    assert snap_fast.spot_arb_skipped_reason is None
    assert len(snap_fast.evm_arb) == 1
    assert snap_fast.evm_arb[0].executable is True
    assert snap_fast.evm_arb[0].execution_blocked_reason is None

    # 2. Medium RPC (250ms in (100, 500]): observation scan runs for H4, but execution is strictly blocked!
    lat_box["ms"] = 250.0
    snap_mid = evm.run_hyperevm_defi_scan()
    assert snap_mid.spot_arb_skipped_reason == "high_rpc_latency"
    assert len(snap_mid.evm_arb) == 1
    assert snap_mid.evm_arb[0].executable is False
    assert snap_mid.evm_arb[0].execution_blocked_reason == "high_rpc_latency"

    # 3. Very slow RPC (650ms > 500ms): skipped completely
    prev_calls = scan_calls["count"]
    lat_box["ms"] = 650.0
    snap_slow = evm.run_hyperevm_defi_scan()
    assert scan_calls["count"] == prev_calls
    assert snap_slow.spot_arb_skipped_reason == "high_rpc_latency"
    assert snap_slow.evm_arb == []

    # 4. Env override HL_HYPEREVM_MAX_OBS_RPC_LATENCY_MS controls observation cutoff
    monkeypatch.setenv("HL_HYPEREVM_MAX_OBS_RPC_LATENCY_MS", "300")
    lat_box["ms"] = 350.0
    snap_env_skip = evm.run_hyperevm_defi_scan()
    assert snap_env_skip.evm_arb == []
    lat_box["ms"] = 200.0
    snap_env_obs = evm.run_hyperevm_defi_scan()
    assert len(snap_env_obs.evm_arb) == 1
    assert snap_env_obs.evm_arb[0].executable is False
    assert snap_env_obs.evm_arb[0].execution_blocked_reason == "high_rpc_latency"
