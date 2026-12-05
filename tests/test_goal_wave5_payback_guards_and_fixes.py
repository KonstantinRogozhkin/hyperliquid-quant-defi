"""Wave 5 regression suite: Capital & Payback API, 4 WLFI thin-book guards, and 3rd-pass audit fixes."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

from fastapi.testclient import TestClient
import httpx
import pandas as pd
import pytest

from hl_quant import cross_usdc_micro_execution as micro
from hl_quant import funding_arb as fa
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_payback as pb
from hl_quant import hl_testnet_executor as ex
from hl_quant import paper_tracker as pt
from hl_quant.api.app import create_app, sanitize_json
from hl_quant.scheduler import WorkerScheduler

NOW_MS = 1_795_800_000_000


def test_wlfi_thin_book_four_guards_spread_depth_oracle_altcap_and_exit_collar() -> None:
    meta = {
        "BTC": ex.AssetSpec("BTC", sz_decimals=4, max_leverage=25),
        "ETH": ex.AssetSpec("ETH", sz_decimals=4, max_leverage=25),
        "WLFI": ex.AssetSpec("WLFI", sz_decimals=0, max_leverage=5),
        "DOGE": ex.AssetSpec("DOGE", sz_decimals=0, max_leverage=10),
    }

    # Rule 3: Altcoin weight cap (8%) while liquid majors keep up to 25% and sum stays 0.0
    neutral = ex.neutralize_target_weights(
        {"BTC": 0.24, "ETH": 0.10, "WLFI": -0.22, "DOGE": -0.22},
        max_gross=0.90,
        max_single_coin_weight=0.25,
        max_alt_coin_weight=0.08,
    )
    assert abs(sum(neutral.values())) < 1e-4
    assert abs(neutral["WLFI"]) <= 0.08 + 1e-6
    assert abs(neutral["DOGE"]) <= 0.08 + 1e-6
    assert neutral["BTC"] > 0.08  # major is not artificially capped at 8%

    # Rule 1 & Rule 2: Entry spread (>45 bps), shallow top-5 L2 depth (<$250 or <5x order), and 1% oracle corridor
    limits = ex.RiskLimits(
        max_entry_spread_bps=45.0,
        min_entry_top5_depth_usd=250.0,
        min_entry_depth_order_mult=5.0,
        max_entry_oracle_dev_pct=1.0,
        max_alt_coin_weight=0.08,
        max_exit_oracle_collar_pct=3.0,
    )
    assert ex.RiskLimits().max_entry_oracle_dev_pct == pytest.approx(1.0)

    bbo = {
        "BTC": (90_000.0, 90_010.0, NOW_MS),  # 1.1 bps spread, deep
        "WLFI": (0.125, 0.135, NOW_MS),  # 769 bps spread & $20 depth -> blocked!
        "DOGE": (0.205, 0.2052, NOW_MS),  # tight spread, but 2.55% above $0.200 oracle -> oracle-blocked!
    }
    depths = {
        "BTC": (50_000.0, 50_000.0),
        "WLFI": (20.0, 18.0),
        "DOGE": (5_000.0, 5_000.0),
    }
    refs = {"BTC": 90_005.0, "WLFI": 0.130, "DOGE": 0.200}

    acct_flat = ex.AccountSnapshot(
        equity_usd=1_000.0,
        free_margin_usd=1_000.0,
        positions_sz={},
        open_orders=[],
        observed_at_ms=NOW_MS,
    )
    adapter = ex.DryRunAdapter()
    res = ex.execute_rebalance_cycle(
        acct_flat,
        {"BTC": 0.08, "WLFI": -0.04, "DOGE": -0.04},
        meta,
        bbo,
        adapter,
        limits=limits,
        now_ms=NOW_MS,
        reference_px=refs,
        book_depth_usd=depths,
    )
    assert "WLFI" in res["thin_book_blocked_coins"]
    assert "DOGE" in res["oracle_band_blocked_coins"]
    # Neither WLFI nor DOGE opened, and EXEC-10 scaled down opposing BTC buy so we don't open unhedged beta
    placed_coins = {o["coin"] for o in adapter.placed}
    assert "WLFI" not in placed_coins
    assert "DOGE" not in placed_coins

    # Rule 4: Reduce-only exit collar protects against -29% thin-book dump when margin is healthy,
    # while low_free_margin (<20%) bypasses the collar for emergency margin shedding.
    bbo_dump = {"WLFI": (0.091, 0.092, NOW_MS)}  # -29% below $0.130 oracle!
    acct_healthy = ex.AccountSnapshot(
        equity_usd=960.0,
        free_margin_usd=800.0,  # 83% free margin >= 20%
        positions_sz={"WLFI": 500.0},
        open_orders=[],
        observed_at_ms=NOW_MS,
        position_notional_usd={"WLFI": 65.0},
    )
    ad_collar = ex.DryRunAdapter()
    ex.execute_rebalance_cycle(
        acct_healthy,
        {"WLFI": 0.0},
        meta,
        bbo_dump,
        ad_collar,
        limits=limits,
        high_water_mark_usd=1_020.0,  # >5% drawdown flatten!
        now_ms=NOW_MS,
        reference_px={"WLFI": 0.130},
    )
    assert len(ad_collar.placed) == 1
    assert ad_collar.placed[0]["reduce_only"] is True
    # Collared near 0.130 * 0.97 = 0.1261 (strictly >= 0.126, NEVER dumped at $0.092!)
    assert ad_collar.placed[0]["limit_px"] >= 0.126

    acct_distressed = ex.AccountSnapshot(
        equity_usd=960.0,
        free_margin_usd=100.0,  # 10.4% free margin < 20% -> bypass collar!
        positions_sz={"WLFI": 500.0},
        open_orders=[],
        observed_at_ms=NOW_MS,
        position_notional_usd={"WLFI": 65.0},
    )
    ad_emerg = ex.DryRunAdapter()
    ex.execute_rebalance_cycle(
        acct_distressed,
        {"WLFI": 0.0},
        meta,
        bbo_dump,
        ad_emerg,
        limits=limits,
        high_water_mark_usd=960.0,
        now_ms=NOW_MS,
        reference_px={"WLFI": 0.130},
    )
    assert len(ad_emerg.placed) == 1
    assert ad_emerg.placed[0]["limit_px"] == pytest.approx(0.092)


def test_payback_payload_and_api_endpoint_plus_hex64_sanitization(tmp_path: Path) -> None:
    (tmp_path / "hl_autopilot").mkdir(parents=True)
    (tmp_path / "hl_spot_perp_paper").mkdir(parents=True)
    (tmp_path / "hl_testnet_attribution").mkdir(parents=True)

    (tmp_path / "hl_spot_perp_paper" / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 99_960.0,
                "hlp_reserve_usd": 60_000.0,
                "hlp_apr_pct": 14.6,
                "cum_funding_usd": 18.0,
                "cum_hlp_yield_usd": 12.0,
                "cum_basis_mtm_usd": -20.0,
                "cum_costs_usd": 50.0,
                "positions": {
                    "PAXG": {
                        "base_symbol": "PAXG",
                        "spot_pair": "PAXG/USDC",
                        "spot_notional_usd": 20_000.0,
                        "perp_notional_usd": 20_000.0,
                        "live_funding_apr_pct": 10.95,
                        "entry_cost_usd": 14.0,
                        "cum_cost_usd": 14.0,
                        "cum_funding_usd": 9.5,
                        "cum_basis_mtm_usd": 0.5,
                        "net_pnl_usd": -4.0,
                        "hours_held": 36.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "hl_autopilot" / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 250_000.0,
                "gross_equity_usd": 249_940.0,
                "net_equity_usd": 249_934.37,
                "equity_usd": 249_934.37,
                "cum_mgmt_fee_usd": 13.7,
                "cum_perf_fee_usd": 0.0,
                "cum_rebalance_cost_usd": 0.0,
                "perf_fee_migrated_v2": True,
                "sleeves": [
                    {"name": "spot_perp_paper", "allocation_usd": 100_000.0, "actual_weight_pct": 40.0},
                    {"name": "cross_dex_paper", "allocation_usd": 87_500.0, "actual_weight_pct": 35.0},
                    {"name": "hip3_paper", "allocation_usd": 62_500.0, "actual_weight_pct": 25.0},
                ],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "hl_testnet_attribution" / "attribution.json").write_text(
        json.dumps(
            {
                "observed_at_ms": NOW_MS,
                "equity_usd": 949.08,
                "open_positions_count": 2,
                "funding_pnl_usd": 1.25,
                "fees_usd": -2.40,
                "realized_price_pnl_usd": -30.0,
                "unrealized_price_pnl_usd": -19.77,
                "net_attributed_pnl_usd": -50.92,
                "per_coin": [
                    {"coin": "WLFI", "position_sz": 0.0, "position_usd": 0.0, "net_pnl_usd": -35.49, "fees_usd": -0.8},
                    {"coin": "INIT", "position_sz": -500.0, "position_usd": 65.0, "net_pnl_usd": 15.21, "fees_usd": -0.4},
                ],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "hl_testnet_hwm.json").write_text(
        json.dumps({"high_water_mark_usd": 1_000.0, "net_external_flow_usd": 1_000.0}),
        encoding="utf-8",
    )

    now = datetime(2026, 11, 28, 20, 0, tzinfo=timezone.utc)
    out = pb.build_payback_payload(tmp_path, now_utc=now)
    by_id = {s["strategy_id"]: s for s in out["strategies"]}
    ap = by_id["autopilot"]
    assert ap["gap_to_start_usd"] == pytest.approx(65.63, abs=0.05)
    assert ap["net_carry_per_day_usd"] > 20.0  # HLP ($24/d) + PAXG ($6/d) - mgmt ($6.85/d) ≈ +$23.15/d
    assert ap["status_code"] == "recovering"
    assert ap["eta_breakeven_days"] is not None and 1.0 <= ap["eta_breakeven_days"] <= 10.0
    assert len(ap["forecast_30d"]) >= 6 and len(ap["forecast_90d"]) >= 9
    assert ap["forecast_30d"][-1]["target_mode_usd"] >= ap["forecast_30d"][-1]["conservative_usd"]

    # HIP-3 idle in cash reports honest waiting status
    assert by_id["hip3_paper"]["status_code"] == "in_cash_waiting"

    # Churn detector attributes WLFI (~70% of -$50.92 loss) vs INIT (+$15.21)
    tn_churn = next(c for c in out["churn_detectors"] if c["strategy_id"] == "testnet_alo_live")
    assert tn_churn["worst_coin"] == "WLFI"
    assert tn_churn["worst_coin_pnl_usd"] == pytest.approx(-35.49)
    assert tn_churn["worst_coin_share_pct"] == pytest.approx(35.49 / 50.92 * 100.0, abs=0.2)
    assert tn_churn["best_coin"] == "INIT"
    assert tn_churn["thin_book_guards_active"] is True

    # FastAPI /api/v1/payback and /api/v1/overview expose payback; bare 64-hex secrets are redacted everywhere
    bare_key = "a1b2c3d4" * 8
    assert sanitize_json({"misc_note": f"leaked {bare_key} key"})["misc_note"] == "leaked 0x[REDACTED_KEY] key"

    client = TestClient(create_app(data_root=tmp_path, build_sha="wave5sha"))
    r_pb = client.get("/api/v1/payback")
    assert r_pb.status_code == 200
    assert r_pb.json()["primary_strategy_id"] == "autopilot"
    r_ov = client.get("/api/v1/overview")
    assert r_ov.status_code == 200
    assert len(r_ov.json()["payback"]["strategies"]) == 6


def test_third_pass_fixes_funding_arb_bybit_leverage_mm_inv_clamp_and_scheduler_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. funding_arb._simulate_on_union populates `tradable` so pre-listing coins don't dilute portfolio returns
    union_idx = pd.Index([1_700_000_000_000 + i * 3_600_000 for i in range(6)], name="hour_ms")
    panel_btc = pd.DataFrame(
        {
            "hl_close": [100.0] * 6,
            "cex_close": [100.0] * 6,
            "spread_h": [0.001] * 6,
            "hl_fund_next": [0.001] * 6,
            "cex_fund_next": [0.0] * 6,
            "hl_ret": [0.0] * 6,
            "cex_ret": [0.0] * 6,
        },
        index=union_idx,
    )
    panel_new = pd.DataFrame(
        {
            "hl_close": [0.0, 0.0, 0.0, 50.0, 50.0, 50.0],
            "cex_close": [0.0, 0.0, 0.0, 50.0, 50.0, 50.0],
            "spread_h": [0.0, 0.0, 0.0, 0.001, 0.001, 0.001],
            "hl_fund_next": [0.0, 0.0, 0.0, 0.001, 0.001, 0.001],
            "cex_fund_next": [0.0] * 6,
            "hl_ret": [0.0] * 6,
            "cex_ret": [0.0] * 6,
        },
        index=union_idx,
    )
    params_fa = fa.Params(lookback_h=1, entry_apr=10.0, exit_apr=5.0)
    costs_fa = fa.Costs()
    sim_btc = fa._simulate_on_union(panel_btc, union_idx, params_fa, costs_fa)
    sim_new = fa._simulate_on_union(panel_new, union_idx, params_fa, costs_fa)
    assert list(sim_new["tradable"].iloc[:3]) == [0.0, 0.0, 0.0]
    assert list(sim_new["tradable"].iloc[3:]) == [1.0, 1.0, 1.0]
    port_fa = fa.portfolio({"BTC": sim_btc, "NEW": sim_new})
    # Hour 1 (before NEW lists) gets 100% of BTC's return (not diluted by 1/2!)
    assert port_fa["ret"].iloc[1] == pytest.approx(sim_btc["ret"].iloc[1])

    # 2. BybitClient.set_leverage rejects empty position list (all([]) vacuous truth) and accepts "3.00" == 3
    bybit_calls = {"set": 0, "pos": 0}

    def bybit_handler(req: httpx.Request) -> httpx.Response:
        if "/position/set-leverage" in str(req.url):
            bybit_calls["set"] += 1
            return httpx.Response(200, json={"retCode": 0, "retMsg": "OK"}, request=req)
        bybit_calls["pos"] += 1
        if bybit_calls["pos"] == 1:
            return httpx.Response(200, json={"retCode": 0, "result": {"list": []}}, request=req)
        return httpx.Response(
            200,
            json={"retCode": 0, "result": {"list": [{"symbol": "ETHUSDT", "leverage": "3.00"}]}},
            request=req,
        )

    monkeypatch.setenv(micro.MAINNET_EXECUTION_ACK_ENV, micro.MAINNET_EXECUTION_ACK_VALUE)
    from decimal import Decimal

    with httpx.Client(transport=httpx.MockTransport(bybit_handler)) as hc:
        bybit = micro.BybitClient(api_key="k", api_secret="s", client=hc)
        # First call: positions() returns [] -> must NOT vacuously short-circuit; POSTs /position/set-leverage!
        res1 = bybit.set_leverage("ETHUSDT", Decimal("3"))
        assert bybit_calls["set"] == 1 and res1["retCode"] == 0
        # Second call: positions() returns "3.00" == Decimal("3") -> short-circuits as "already_set"!
        res2 = bybit.set_leverage("ETHUSDT", Decimal("3"))
        assert res2["status"] == "already_set" and bybit_calls["set"] == 1

    # 3. MM compute_as_quotes clamps bid/ask order size to remaining max_inventory_usd headroom
    spec = ex.AssetSpec("ETH", sz_decimals=4, max_leverage=25)
    params = mm.ASParams(base_order_usd=100.0, max_inventory_usd=200.0, min_order_usd=10.0)
    book = mm.L2BookSnapshot("ETH", NOW_MS, 2000.0, 2000.2, 10.0, 10.0, 0.0, 2000.1, 2000.1, 1.0)
    # Long 0.095 ETH = $190.0095 -> only ~$10 remaining headroom before $200 max_inventory_usd!
    dec = mm.compute_as_quotes(book, spec, inventory_sz=0.095, sigma_tau_bps=5.0, params=params)
    if dec.bid_px is not None and dec.bid_sz > 0:
        assert 0.095 * book.mid_px + dec.bid_px * dec.bid_sz <= 200.0 + 1e-3
    assert mm._is_ambiguous_order_status("ok") is True
    assert mm._is_ambiguous_order_status("resting") is False
    assert mm._is_ambiguous_order_status("error:Post only") is False

    # 4. Scheduler does NOT send phantom "🟢 восстановлен" recovery alert if prior failure alert was suppressed
    sent_alerts: list[str] = []
    rc_box = [1]
    sched = WorkerScheduler(
        data_dir=tmp_path,
        telegram_enabled=True,
        runner=lambda *_a, **_kw: rc_box[0],
        alert_sender=lambda html_msg: sent_alerts.append(html_msg),
        alert_cooldown_s=3600.0,
        readonly_retry_delay_s=0.0,
    )
    job = next(j for j in sched.jobs if j.readonly and j.is_enabled()[0])
    # Simulate an earlier cooldown timestamp on this job WITHOUT an active failure alert
    sched._last_failure_alert_mono[job.name] = 1e12  # future monotonic -> suppresses failure alert!
    assert sched.run_job(job) == 1
    assert sent_alerts == []
    rc_box[0] = 0
    assert sched.run_job(job) == 0
    assert sent_alerts == []  # no phantom recovery alert!


def test_metamodel_tick_hour_ms_cold_start_damping_and_inter_boundary_xs_freeze(tmp_path: Path) -> None:
    # 1. Payback respects `tick_hour_ms` (48h = 2.0d, NOT 13/24=0.54d), excludes tick-0 bootstrap cost,
    #    and damps short-sample negative fan projection instead of crashing linearly to $80k.
    mm_dir = tmp_path / "hl_metamodel"
    mm_dir.mkdir(parents=True)
    t0 = 1_795_680_000_000
    tick_rows = [
        {
            "tick_hour_ms": t0 + i * 4 * 3_600_000,
            "equity_usd": 100_000.0 - 40.0 - i * 15.0,
            "net_pnl_usd": -40.0 if i == 0 else -15.0,
            "price_pnl_usd": 0.0,
            "fund_pnl_usd": 0.0 if i == 0 else -3.0,
            "cost_pnl_usd": -40.0 if i == 0 else -12.0,
            "turnover": 0.80 if i == 0 else 0.24,
        }
        for i in range(13)  # 12 intervals * 4h = 48h = exactly 2.0 days
    ]
    pd.DataFrame(tick_rows).to_parquet(mm_dir / "ticks.parquet", index=False)
    (mm_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": tick_rows[-1]["equity_usd"],
                "cum_funding_usd": -36.0,
                "cum_costs_usd": 184.0,  # $40 cold-start + 12 * $12 ongoing ($144 over 2.0d = $72/d)
                "positions": {"BTC": {"hl_weight": -0.04, "cex_weight": 0.04, "cex_legs": {"bybit": 0.04}}},
            }
        ),
        encoding="utf-8",
    )
    out = pb.build_payback_payload(tmp_path, now_utc=datetime(2026, 11, 29, 0, 0, tzinfo=timezone.utc))
    mm_ch = next(c for c in out["churn_detectors"] if c["strategy_id"] == "metamodel_paper")
    mm_st = next(s for s in out["strategies"] if s["strategy_id"] == "metamodel_paper")
    assert mm_ch["days_observed"] == pytest.approx(2.0)
    assert mm_ch["daily_fee_burn_usd"] == pytest.approx(72.0)  # excludes $40 tick-0 cold-start fee!
    # Damped 30d fan stays above $99,000 instead of linearly crashing to < $96,000
    assert mm_st["forecast_30d"][-1]["current_pace_usd"] > 99_200.0

    # 2. scale_high_turnover_sleeves keeps carry_best_cex at 0.40 and scales xs sleeves to 35%
    scaled = {s.spec.name: s.weight for s in pt.scale_high_turnover_sleeves(pt.default_frozen_metamodel(), xs_scale=0.35)}
    assert scaled["carry_best_cex_L168_in5"] == pytest.approx(0.400)
    assert scaled["xs_rev_L24_r12"] == pytest.approx(0.379 * 0.35, abs=1e-5)
    assert scaled["xs_mom_L72_r24"] == pytest.approx(0.221 * 0.35, abs=1e-5)

    # 3. Cross-sectional sleeve weights stay frozen at non-canonical 4h ticks even if rolling coin set shifts
    xs_only = [s for s in pt.default_frozen_metamodel() if s.spec.name == "xs_rev_L24_r12"]
    # Canonical 12:00 UTC eval_h means market.hours[-1] == 11:00 UTC (epoch hour % 12 == 11 -> eval_h % 12 == 0).
    # Note: causal_liquid_mask uses min_periods=360h, so provide 400 hours of history!
    base_h = (1_795_680_000_000 // (24 * 3_600_000)) * (24 * 3_600_000)
    hours_11 = [base_h + 11 * 3_600_000 - (399 - i) * 3_600_000 for i in range(400)]
    assert ((hours_11[-1] + 3_600_000) // 3_600_000) % 12 == 0

    def _mk_xs_market(hrs: list[int], coins: list[str]) -> pt.af.WideMarket:
        import math as _m

        rows = []
        for idx_c, c in enumerate(coins):
            for k_h, h_ms in enumerate(hrs):
                px = 100.0 * (1.0 + 0.002 * (idx_c + 1) * (k_h / len(hrs)) + 0.005 * _m.sin(k_h * 0.7 + idx_c))
                rows.append(
                    {
                        "hour_ms": h_ms,
                        "coin": c,
                        "hl_close": px,
                        "hl_fund_next": 0.0,
                        "hl_rate_h": 0.0,
                        "hl_notional_usd": 10_000_000.0,
                        "bybit_close": px,
                        "bybit_fund_next": 0.0,
                        "bybit_rate_h": 0.0,
                        "bybit_notional_usd": 10_000_000.0,
                    }
                )
        return pt.af.build_wide_market(pd.DataFrame(rows))

    coins_t1 = ["BTC", "ETH", "SOL", "DOGE", "AVAX", "LINK"]
    mkt_11 = _mk_xs_market(hours_11, coins_t1)
    cached_out: dict[str, dict[str, float]] = {}
    t_12 = pt.compute_latest_target_positions(mkt_11, xs_only, out_sleeve_hl_weights=cached_out)
    assert "xs_rev_L24_r12" in cached_out and len(t_12) >= 2

    # 4 hours later: last hour = 15:00 -> eval_h = 16:00 (NOT a 12h boundary!), and coin #7 "SUI" enters universe!
    hours_15 = hours_11 + [hours_11[-1] + k * 3_600_000 for k in (1, 2, 3, 4)]
    mkt_15 = _mk_xs_market(hours_15, coins_t1 + ["SUI"])
    t_16_frozen = pt.compute_latest_target_positions(
        mkt_15, xs_only, prev_sleeve_hl_weights=cached_out
    )
    assert t_16_frozen == t_12  # zero spurious mid-period turnover!

