from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest
from typer.testing import CliRunner

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_autopilot as ap
from hl_quant import hl_cex_dex_paper as cxd
from hl_quant import hl_stat_arb_paper as sa
from hl_quant import hl_testnet_executor as ex


def _load_cli_module(rel_path: str, name: str):
    root = Path(__file__).resolve().parents[1]
    path = root / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_stat_arb_vol_parity_sizing_and_breakout_divergence_filter(tmp_path: Path) -> None:
    """Volatile pairs get smaller clips than low-vol pairs; violent 1-leg breakouts are rejected."""
    t0 = 1_796_000_000_000
    # Construct 3 pairs over 80 bars:
    # 1) ETH/BTC: tight stationary oscillation + clean 2.3z mean-reversion signal (both legs calm)
    # 2) DOGE/WIF: 3x wider oscillation + clean 2.3z signal -> smaller vol-parity notional than ETH/BTC!
    # 3) AVAX/LINK: LINK flat while AVAX explodes +18% over last 6 bars -> blocked by momentum_breakout!
    eth = [3000.0 * (1.0 + (0.004 if i % 2 == 0 else -0.004)) for i in range(79)] + [3000.0 * 1.011]
    btc = [90000.0 for _ in range(80)]

    doge = [0.30 * (1.0 + (0.012 if i % 2 == 0 else -0.012)) for i in range(79)] + [0.30 * 1.033]
    wif = [2.0 for _ in range(80)]

    avax = [35.0 * (1.0 + (0.003 if i % 2 == 0 else -0.003)) for i in range(74)] + [
        35.0 * (1.03 ** k) for k in range(1, 7)
    ]
    link = [18.0 * (1.0 + (0.001 if i % 2 == 0 else -0.001)) for i in range(80)]

    closes = {
        "ETH": eth,
        "BTC": btc,
        "DOGE": doge,
        "WIF": wif,
        "AVAX": avax,
        "LINK": link,
    }
    books = {
        c: ([(closes[c][-1] * 0.9999, 50_000.0)], [(closes[c][-1] * 1.0001, 50_000.0)])
        for c in closes
    }
    cfg = sa.StatArbPaperConfig(
        entry_z=2.0,
        stop_z=3.1,
        enable_vol_scaled_sizing=True,
        enable_vol_parity_sizing=True,
        max_vol_scale=1.35,
        enable_breakout_divergence_filter=True,
        max_leg_breakout_z=3.2,
        min_tp_cost_mult=1.0,
    )
    res = sa.run_stat_arb_paper_tick(
        None,
        state_dir=tmp_path / "sa",
        cfg=cfg,
        now_ms=t0,
        pairs=(("ETH", "BTC"), ("DOGE", "WIF"), ("AVAX", "LINK")),
        candle_closes=closes,
        live_marks={c: closes[c][-1] for c in closes},
        l2_books=books,
    )
    pos = res["state"]["positions"]
    assert "ETH/BTC" in pos
    assert "DOGE/WIF" in pos
    assert "AVAX/LINK" not in pos
    # Low-vol ETH/BTC receives larger notional than 3x noisier DOGE/WIF under 14d vol-parity
    assert pos["ETH/BTC"]["notional_a_usd"] > pos["DOGE/WIF"]["notional_a_usd"] * 1.5
    rej = res["state"].get("recent_gate_rejections") or []
    assert any(r.get("symbol") == "AVAX/LINK" and r.get("reason_raw") == "momentum_breakout" for r in rej)


def test_autopilot_stat_arb_never_zeroed_by_short_age_and_scales_post_14d() -> None:
    """Active profitable Stat-Arb (<7d age, readiness_cap=0) gets 8% pre-gate and 15-18% post-14d gate."""
    sleeves_pre = {
        "spot_perp_paper": {"active": True, "positions_count": 2, "deployed_frac": 0.85, "returns": [0.001] * 12},
        "stat_arb_paper": {
            "active": True,
            "positions_count": 2,
            "deployed_frac": 0.65,
            "equity_usd": 100_446.47,
            "starting_capital_usd": 100_000.0,
            "days_tracked": 3,
            "readiness_tier": "Observation",
            "readiness_cap_weight": 0.0,
            "trailing_dd_pct": 0.3,
            "returns": [0.0015] * 12,
        },
        "tier0_lending_reserve": {"active": True, "apr_pct": 10.42},
        "hlp_savings_reserve": {"active": True, "apr_pct": 11.28},
    }
    cfg = ap.AutopilotConfig(
        enforce_readiness_caps=True,
        enable_go_live_gate_scaling=True,
        min_stat_arb_weight=0.0,
    )
    w_pre = ap.compute_autopilot_target_weights(sleeves_pre, cta_active=False, cfg=cfg)
    assert w_pre["stat_arb_paper"] == pytest.approx(0.08, abs=1e-4)

    cfg_live = ap.AutopilotConfig(
        enforce_readiness_caps=True,
        enable_go_live_gate_scaling=True,
        min_stat_arb_weight=0.10,
    )
    sleeves_post = {k: dict(v) for k, v in sleeves_pre.items()}
    sleeves_post["stat_arb_paper"]["days_tracked"] = 16
    sleeves_post["stat_arb_paper"]["go_live_gate_passed"] = True
    sleeves_post["stat_arb_paper"]["readiness_tier"] = "Curated Core"
    sleeves_post["stat_arb_paper"]["readiness_cap_weight"] = 0.25
    w_post = ap.compute_autopilot_target_weights(sleeves_post, cta_active=False, cfg=cfg_live)
    assert 0.15 <= w_post["stat_arb_paper"] <= 0.18 + 1e-6


def test_cex_dex_dynamic_slip_payback_gate_and_calibrated_ewma_gate(tmp_path: Path) -> None:
    """High-APR pair with 9 bps L2 slip (above static 4 bps cap) opens on adaptive $4k clip when payback <= 18h."""
    t0 = 1_796_000_000_000
    state_dir = tmp_path / "cex_dex"

    hl_q = {
        "SKY": cds.DexMarketQuote("hyperliquid", "SKY", "SKY", 0.10, 0.00022, 192.72, 25_000_000.0, 12_000_000.0, 1.0, funding_interval_h=1.0),
    }
    bybit_q = {
        "SKY": cds.DexMarketQuote("bybit", "SKY", "SKYUSDT", 0.10, 0.0, 0.0, 40_000_000.0, 15_000_000.0, 1.0, funding_interval_h=1.0),
    }

    # Book has $3,200 at 4 bps half-spread/leg (8 bps combined > 4 bps static cap!) and 22 bps deeper on $8k clip
    def _book(venue: str, _sym: str, _coin: str = ""):
        if venue == "hyperliquid":
            return [(0.09996, 32_000.0), (0.09978, 500_000.0)], [(0.10004, 32_000.0), (0.10022, 500_000.0)]
        return [(0.09996, 32_000.0), (0.09978, 500_000.0)], [(0.10004, 32_000.0), (0.10022, 500_000.0)]

    cfg = cxd.CexDexPaperConfig(
        slot_notional_usd=8_000.0,
        entry_apr_pct=22.0,
        min_persistence_ticks=2,
        max_l2_slip_bps=4.0,
        min_exec_basis_bps=-15.0,
        enable_adaptive_clip_sizing=True,
        min_adaptive_clip_usd=2_500.0,
        enable_dynamic_slip_payback_gate=True,
        max_dynamic_l2_slip_bps=16.0,
        max_dynamic_slip_payback_hours=24.0,
        ewma_alpha=0.45,
        ewma_entry_gate_ratio=0.85,
        enforce_cex_settlement_clock=False,
    )
    # Seed prior cold EWMA (12%) to verify persistence advances in parallel and calibrated ewma_gate unlocks by tick 2
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "state.json").write_text(
        '{"starting_capital_usd": 100000.0, "equity_usd": 100000.0, "ewma_apr_by_key": {"SKY@bybit:short_hl": 12.0}}',
        encoding="utf-8",
    )

    cxd.run_cex_dex_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0,
        hl_quotes=hl_q,
        cex_quotes_by_venue={"bybit": bybit_q, "okx": {}, "binance": {}},
        book_fetcher=_book,
    )
    r2 = cxd.run_cex_dex_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + 4 * 3_600_000,
        hl_quotes=hl_q,
        cex_quotes_by_venue={"bybit": bybit_q, "okx": {}, "binance": {}},
        book_fetcher=_book,
    )
    assert "SKY" in r2["state"]["positions"]
    pos_sky = r2["state"]["positions"]["SKY"]
    assert 2_500.0 <= pos_sky["leg_notional_usd"] <= 5_000.0
    assert pos_sky["entry_l2_slip_bps"] > cfg.max_l2_slip_bps
    assert pos_sky["entry_breakeven_hours"] <= 18.0


def test_testnet_executor_blocks_crowd_squeeze_above_50pct_apr_and_enforces_5k_depth(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Default Testnet ALO executor blocks |funding_apr| > 50% (TRUMP/SKY/WLFI) and <$5k depth while allowing closes."""
    mod = _load_cli_module("scripts/analytics/run_hl_testnet_executor.py", "run_hl_testnet_executor_sprint3")

    # 1. Verify toxic_asset_blocked_coins blocks |funding_apr| > 50% both via funding_apr_pct and raw hourly funding
    limits = ex.RiskLimits(max_abs_funding_apr_pct=50.0, min_entry_top5_depth_usd=5_000.0)
    blocked = ex.toxic_asset_blocked_coins(
        ("BTC", "TRUMP", "SKY", "WLFI"),
        {
            "BTC": {"funding": 0.00001, "day_ntl_vlm_usd": 200_000_000.0, "open_interest_usd": 80_000_000.0},
            "TRUMP": {"funding": -0.00009, "day_ntl_vlm_usd": 90_000_000.0, "open_interest_usd": 30_000_000.0},  # -78.8% APR
            "SKY": {"funding_apr_pct": 64.0, "day_ntl_vlm_usd": 90_000_000.0, "open_interest_usd": 30_000_000.0},
            "WLFI": {"funding_apr_pct": -110.0, "day_ntl_vlm_usd": 90_000_000.0, "open_interest_usd": 30_000_000.0},
        },
        limits,
    )
    assert blocked == {"TRUMP", "SKY", "WLFI"}

    # 2. Verify CLI runner defaults to max_abs_funding_apr_pct == 50.0 and min_entry_top5_depth_usd == 5_000.0
    captured: dict[str, object] = {}
    for env_k in (
        "HL_TESTNET_MAX_ABS_FUNDING_APR_PCT",
        "HL_TESTNET_MIN_TOP5_DEPTH_USD",
        "HL_TESTNET_BLOCKED_COINS",
        "HL_TESTNET_ACCOUNT_ADDRESS",
        "HL_TESTNET_PRIVATE_KEY",
    ):
        monkeypatch.delenv(env_k, raising=False)
    monkeypatch.setattr(mod, "_load_dotenv", lambda _p: None)
    monkeypatch.setattr(
        ex,
        "fetch_testnet_meta",
        lambda _c: {"BTC": ex.AssetSpec(coin="BTC", sz_decimals=5, max_leverage=20, only_isolated=False)},
    )
    monkeypatch.setattr(
        ex,
        "fetch_testnet_book_tops_and_depth",
        lambda _c, _coins, open_orders=None: ({"BTC": (90_000.0, 90_005.0, 1000)}, {"BTC": (50_000.0, 50_000.0)}),
    )
    monkeypatch.setattr(mod.risk, "fetch_testnet_asset_ctxs", lambda _c: {})
    monkeypatch.setattr(ex, "fetch_testnet_funding_apr", lambda _c: {})

    def _capture_cycle(*_args, **kwargs):
        captured["limits"] = kwargs["limits"]
        return {
            "status": "dry_run",
            "equity_usd": 10_000.0,
            "free_margin_usd": 10_000.0,
            "target_weights": {},
            "orders": [],
            "results": [],
        }

    monkeypatch.setattr(ex, "execute_rebalance_cycle", _capture_cycle)
    res = CliRunner().invoke(
        mod.app,
        [
            "--targets",
            "BTC=0.10",
            "--hwm-state",
            str(tmp_path / "hwm.json"),
            "--mm-audit-log",
            str(tmp_path / "mm_audit.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res.exit_code == 0, res.output
    lim = captured["limits"]
    assert isinstance(lim, ex.RiskLimits)
    assert lim.max_abs_funding_apr_pct == pytest.approx(50.0)
    assert lim.min_entry_top5_depth_usd == pytest.approx(5_000.0)
    assert lim.blocked_coins == ex.DEFAULT_TESTNET_BLOCKED_COINS


def test_review_fixes_mm_tkan_clock_micro_alpha_hedge_funding_freshness_and_hip3_subhourly(tmp_path: Path) -> None:
    """Regression suite covering all 4 PR #97 review findings."""
    from datetime import datetime, timezone
    import json

    import httpx
    import numpy as np
    import pandas as pd

    from hl_quant import hl_hip3_builder_arb as hip3
    from hl_quant import hl_hip3_paper as hp
    from hl_quant import hl_lob_tkan as tkan
    from hl_quant import hl_micro_alpha_paper as mapaper
    from hl_quant import hl_mm_avellaneda_stoikov as mm
    from scripts.analytics import run_hl_mm_paper_tick as mm_cli

    # 1. MM T-KAN warm-up preserves paper accounting observed_at_ms (15m coin_dt_s, not 1s!)
    rng = np.random.default_rng(11)
    df = pd.DataFrame(
        {
            "imbalance1": rng.uniform(-0.8, 0.8, size=150),
            "imbalance5": rng.uniform(-0.8, 0.8, size=150),
            "micro_disp_bps": rng.normal(0.0, 1.0, size=150),
            "spread_bps": rng.uniform(2.0, 5.0, size=150),
        }
    )
    fc = tkan.TemporalKANSplineForecaster(n_knots=5, lags=(0, 1, 4), max_pred_bps=8.0)
    x_m, f_names = fc.build_lagged_matrix(df)
    fc.fit(x_m, 3.0 * df["imbalance1"].to_numpy(), feature_names=f_names)
    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    (cal_dir / "tkan_models.json").write_text(json.dumps({"xyz:ANT": fc.to_dict()}), encoding="utf-8")

    prev_paper_ms = 1_796_000_000_000
    mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=("xyz:ANT",),
        out_subdir="hl_mm_paper_queue",
        snapshots={"xyz:ANT": ([(99.99, 50.0)], [(100.01, 50.0)])},
        params=mm.ASParams.retargeted_hip3_growth(),
        now_ms=prev_paper_ms,
    )
    step_c = {"k": 0}

    def _l2_handler(req: httpx.Request) -> httpx.Response:
        step_c["k"] += 1
        k = step_c["k"]
        obs = prev_paper_ms + 893_000 + (k * 250 if k < 6 else 6_500)
        return httpx.Response(
            200,
            json={
                "time": obs,
                "levels": [[{"px": "100.01", "sz": "120.0"}], [{"px": "100.03", "sz": "40.0"}]],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_l2_handler)) as client:
        mm_cli.warm_up_tkan_micro_burst(tmp_path, client, coins=("xyz:ANT",), steps=6, step_sleep_s=0.0)
        doc_after_warmup = json.loads((tmp_path / "hl_mm_paper_queue" / "summary.json").read_text(encoding="utf-8"))
        # Paper accounting clock MUST remain at prev_paper_ms (15m earlier), NOT overwritten by warm-up!
        assert doc_after_warmup["observed_at_ms"] == prev_paper_ms
        assert doc_after_warmup["summaries"]["xyz:ANT"]["observed_at_ms"] == prev_paper_ms
        assert doc_after_warmup["summaries"]["xyz:ANT"]["tkan_observed_at_ms"] > prev_paper_ms

    # 2 & 4. Micro-Alpha: accrues signed funding on BTC beta-hedge leg AND blocks stale snapshot when only marks exist
    ma_cfg = mapaper.MicroAlphaPaperConfig(
        settlement_min_capture_1m_bps=5.0,
        settlement_min_capture_5m_bps=5.0,
        settlement_max_hold_minutes=8.0,
        settlement_post_hour_max_minutes=5.0,
        min_tick_interval_ms=60_000,
        enforce_settlement_entry_window=True,
        settlement_beta_hedge=True,
        max_funding_age_minutes=75.0,
    )
    t_1158 = int(datetime(2026, 12, 2, 11, 58, tzinfo=timezone.utc).timestamp() * 1000)
    snap_ma = {
        "observed_at_ms": t_1158 - 15 * 60_000,
        "clusters": [],
        "funding_micro": [
            {
                "coin": "PENDLE",
                "open_interest_usd": 35_000_000.0,
                "mark_px": 5.0,
                "funding_hourly_bps": 8.0,
                "receiver_side": "short",
                "net_capture_1m_bps": 14.0,
                "net_capture_5m_bps": 15.0,
                "beta_btc": 1.0,
            },
            {
                "coin": "BTC",
                "open_interest_usd": 500_000_000.0,
                "mark_px": 90_000.0,
                "funding_hourly_bps": 2.0,  # Long BTC hedge PAYS +2.0 bps ($0.80 on $4,000)!
                "receiver_side": "short",
                "net_capture_1m_bps": 1.0,
                "net_capture_5m_bps": 1.0,
            },
        ],
    }
    ma_dir = tmp_path / "ma_rev"
    mapaper.run_micro_alpha_paper_tick(
        state_dir=ma_dir,
        cfg=ma_cfg,
        now_ms=t_1158,
        snapshot=snap_ma,
        live_marks={"PENDLE": 5.0, "BTC": 90_000.0},
    )
    t_1203 = int(datetime(2026, 12, 2, 12, 3, tzinfo=timezone.utc).timestamp() * 1000)
    r_ma_close = mapaper.run_micro_alpha_paper_tick(
        state_dir=ma_dir,
        cfg=ma_cfg,
        now_ms=t_1203,
        snapshot=snap_ma,
        live_marks={"PENDLE": 5.0, "BTC": 90_000.0},
    )
    tr_close = [t for t in r_ma_close["trades"] if t["action"] == "SETTLEMENT_CLOSE"][0]
    # Primary short PENDLE receives +8 bps ($3.20), long BTC hedge pays -2 bps (-$0.80), exit fees = -$1.20 -> +$1.20!
    assert tr_close["net_pnl_usd"] == pytest.approx(1.20, abs=0.02)

    # Next hour at 13:58 UTC (snapshot is now 135m > 75m old!): marks-only MUST NOT reopen stale signal!
    t_1358 = int(datetime(2026, 12, 2, 13, 58, tzinfo=timezone.utc).timestamp() * 1000)
    r_stale = mapaper.run_micro_alpha_paper_tick(
        state_dir=ma_dir,
        cfg=ma_cfg,
        now_ms=t_1358,
        snapshot=snap_ma,
        live_marks={"PENDLE": 5.0, "BTC": 90_000.0},
    )
    assert r_stale["state"]["settlement_positions"] == {}

    # When live funding is refreshed via metaAndAssetCtxs (e.g. PENDLE +8.0 bps, BTC +1.0 bps), reopening succeeds!
    t_1458 = int(datetime(2026, 12, 2, 14, 58, tzinfo=timezone.utc).timestamp() * 1000)
    r_refreshed = mapaper.run_micro_alpha_paper_tick(
        state_dir=ma_dir,
        cfg=ma_cfg,
        now_ms=t_1458,
        snapshot=snap_ma,
        live_marks={"PENDLE": 5.0, "BTC": 90_000.0},
        live_funding_hourly_bps={"PENDLE": 8.0, "BTC": 1.0},
    )
    assert "PENDLE" in r_refreshed["state"]["settlement_positions"]

    # 3. HIP-3 sub-hourly checks (:12, :24, :42, :54) accumulate actual elapsed fraction of an hour, not 1.0h per check!
    t_h0 = 1_764_601_200_000
    h_dir = tmp_path / "hip3_sub"
    books = {"xyz:NVDA": ([(139.99, 500.0)], [(140.01, 500.0)]), "io:NVDA": ([(139.99, 500.0)], [(140.01, 500.0)])}

    def _mk_hip3(short_apr: float) -> list[hip3.Hip3BuilderMarket]:
        return [
            hip3.Hip3BuilderMarket("xyz", "TradeXYZ", "xyz:NVDA", "NVDA", 140.0, 140.0, 0.0, short_apr / 876_000.0, short_apr, 8e6, 5e6, False, 20, growth_mode=True),
            hip3.Hip3BuilderMarket("io", "IO", "io:NVDA", "NVDA", 140.0, 140.0, 0.0, 0.0, 0.0, 8e6, 5e6, False, 20, growth_mode=True),
        ]

    h_cfg = hp.Hip3PaperConfig(
        entry_apr_pct=20.0,
        exit_apr_pct=-12.0,
        min_clean_streak=1,
        use_ewma_entry_gate=False,
        enable_two_tier_exit_hysteresis=True,
        hysteresis_min_neg_hours=5,
        exit_confirm_ticks=3,
        min_negative_exit_ticks=3,
        min_streak_spacing_hours=1.0,
        min_tick_interval_ms=600_000,
        block_off_hours_entries=False,
        defer_off_hours_soft_exits=False,
    )
    hp.run_hip3_paper_tick(None, state_dir=h_dir, cfg=h_cfg, now_ms=t_h0, markets=_mk_hip3(35.0), book_fetcher=lambda s: books[s])
    # Run 4 sub-hourly negative checks across only 60 real minutes (+15m, +30m, +45m, +60m):
    # neg_carry_streak_hours MUST be ~1.0h (NOT 4.0h-5.0h!) and position MUST remain open!
    for m_off, ex_only in ((15, True), (30, False), (45, True), (60, False)):
        r_sub = hp.run_hip3_paper_tick(
            None,
            state_dir=h_dir,
            cfg=h_cfg,
            now_ms=t_h0 + m_off * 60_000,
            markets=_mk_hip3(-15.0),
            book_fetcher=lambda s: books[s],
            exit_only=ex_only,
        )
    assert "NVDA" in r_sub["state"]["positions"]
    assert r_sub["state"]["positions"]["NVDA"]["neg_carry_streak_hours"] == pytest.approx(1.0, abs=0.05)


def test_pr97_followup_cex_dex_subhourly_hysteresis_sandbox_cap_and_settled_funding(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify 30m cex_dex hysteresis elapsed hours, Sandbox readiness cap precedence, and :00 settled funding."""
    from datetime import datetime, timezone

    from hl_quant import hl_micro_alpha_paper as mapaper

    # 1. CEX-DEX sub-hourly (:19/:49 + :12/:42) checks accumulate actual elapsed hours, not 1.0h per check!
    t0 = 1_796_100_000_000
    cxd_dir = tmp_path / "cxd_sub"

    def _cxd_quotes(hl_apr: float) -> tuple[dict[str, cds.DexMarketQuote], dict[str, cds.DexMarketQuote]]:
        return (
            {
                "ETH": cds.DexMarketQuote(
                    "hyperliquid", "ETH", "ETH", 3_000.0, hl_apr / 876_000.0, hl_apr, 80e6, 40e6, 1.0, funding_interval_h=1.0
                )
            },
            {
                "ETH": cds.DexMarketQuote(
                    "bybit", "ETH", "ETHUSDT", 3_000.0, 0.0, 0.0, 120e6, 50e6, 1.0, funding_interval_h=1.0
                )
            },
        )

    def _tight_book(_v: str, _s: str, _c: str = ""):
        return [(2999.95, 500.0)], [(3000.05, 500.0)]

    cxd_cfg = cxd.CexDexPaperConfig(
        entry_apr_pct=20.0,
        min_persistence_ticks=1,
        ewma_entry_gate_ratio=0.0,
        enforce_cex_settlement_clock=False,
        enable_two_tier_exit_hysteresis=True,
        hysteresis_min_neg_hours=5,
        min_tick_interval_ms=300_000,
    )
    hl_open, bybit_open = _cxd_quotes(120.0)
    r0_cxd = cxd.run_cex_dex_paper_tick(
        None,
        state_dir=cxd_dir,
        cfg=cxd_cfg,
        now_ms=t0,
        hl_quotes=hl_open,
        cex_quotes_by_venue={"bybit": bybit_open, "okx": {}, "binance": {}},
        book_fetcher=_tight_book,
    )
    assert "ETH" in r0_cxd["state"]["positions"]

    # 5 checks over 2.5 real hours (every 30m at -18% APR): MUST accumulate 2.5h (< 5h) and NOT exit prematurely!
    hl_neg, bybit_neg = _cxd_quotes(-18.0)
    for step_idx in range(1, 6):
        r_cxd = cxd.run_cex_dex_paper_tick(
            None,
            state_dir=cxd_dir,
            cfg=cxd_cfg,
            now_ms=t0 + step_idx * 1_800_000,
            hl_quotes=hl_neg,
            cex_quotes_by_venue={"bybit": bybit_neg, "okx": {}, "binance": {}},
            book_fetcher=_tight_book,
            exit_only=(step_idx % 2 == 1),
        )
    assert "ETH" in r_cxd["state"]["positions"]
    assert r_cxd["state"]["positions"]["ETH"]["neg_carry_streak_hours"] == pytest.approx(2.5, abs=0.05)

    # After 5 more 30m checks (total 5.0 real hours), hysteresis reaches 5.0h and cleanly closes ETH!
    for step_idx in range(6, 11):
        r_cxd = cxd.run_cex_dex_paper_tick(
            None,
            state_dir=cxd_dir,
            cfg=cxd_cfg,
            now_ms=t0 + step_idx * 1_800_000,
            hl_quotes=hl_neg,
            cex_quotes_by_venue={"bybit": bybit_neg, "okx": {}, "binance": {}},
            book_fetcher=_tight_book,
        )
    assert "ETH" not in r_cxd["state"]["positions"]

    # 2. Autopilot Sandbox readiness cap (10%) MUST NOT be overridden to 16% when days_tracked >= 14!
    sleeves_sandbox = {
        "spot_perp_paper": {
            "active": True,
            "equity_usd": 100_500.0,
            "starting_capital_usd": 100_000.0,
            "positions_count": 3,
            "deployed_frac": 0.90,
            "days_tracked": 20,
            "trailing_dd_pct": 0.2,
            "readiness_tier": "Curated Core",
            "readiness_cap_weight": 0.35,
            "returns": [0.0005] * 20,
            "returns_dt_hours": [24.0] * 20,
        },
        "stat_arb_paper": {
            "active": True,
            "equity_usd": 101_200.0,
            "starting_capital_usd": 100_000.0,
            "positions_count": 2,
            "deployed_frac": 0.85,
            "days_tracked": 16,
            "go_live_gate_passed": True,
            "trailing_dd_pct": 0.2,
            "readiness_tier": "Sandbox",
            "readiness_cap_weight": 0.10,
            "returns": [0.0012] * 16,
            "returns_dt_hours": [24.0] * 16,
        },
        "tier0_lending_reserve": {"active": True, "apr_pct": 10.42, "yield_stack_apr_pct": 8.5, "yield_stack_healthy": True},
        "hlp_savings_reserve": {"active": True, "apr_pct": 11.28},
    }
    cfg_sb = ap.AutopilotConfig(
        enforce_readiness_caps=True,
        enable_go_live_gate_scaling=True,
        min_stat_arb_weight=0.10,
    )
    w_sb = ap.compute_autopilot_target_weights(sleeves_sandbox, cta_active=False, cfg=cfg_sb)
    assert w_sb["stat_arb_paper"] <= 0.10 + 1e-6

    # 3. Micro-Alpha :58 -> :03 exit credits realized :00 settlement funding even when :03 live funding resets/flips!
    t_1158 = int(datetime(2026, 12, 2, 11, 58, tzinfo=timezone.utc).timestamp() * 1000)
    t_1203 = int(datetime(2026, 12, 2, 12, 3, tzinfo=timezone.utc).timestamp() * 1000)
    ma_cfg = mapaper.MicroAlphaPaperConfig(
        min_tick_interval_ms=120_000,
        enforce_settlement_entry_window=True,
        settlement_beta_hedge=True,
        settlement_slot_notional_usd=4_000.0,
    )
    snap_ma = {
        "observed_at_ms": t_1158 - 600_000,
        "clusters": [],
        "funding_micro": [
            {
                "coin": "PENDLE",
                "mark_px": 5.0,
                "open_interest_usd": 25_000_000.0,
                "funding_hourly_bps": 7.0,
                "receiver_side": "short",
                "net_capture_1m_bps": 10.0,
                "net_capture_5m_bps": 10.0,
                "beta_btc": 1.0,
            },
            {
                "coin": "BTC",
                "mark_px": 90_000.0,
                "open_interest_usd": 500_000_000.0,
                "funding_hourly_bps": 1.5,
                "receiver_side": "short",
                "net_capture_1m_bps": 1.0,
                "net_capture_5m_bps": 1.0,
            },
        ],
    }
    ma_dir = tmp_path / "ma_settled"
    # At 11:58 UTC, pre-settlement live funding is +8.0 bps on PENDLE and +2.0 bps on BTC
    mapaper.run_micro_alpha_paper_tick(
        state_dir=ma_dir,
        cfg=ma_cfg,
        now_ms=t_1158,
        snapshot=snap_ma,
        live_marks={"PENDLE": 5.0, "BTC": 90_000.0},
        live_funding_hourly_bps={"PENDLE": 8.0, "BTC": 2.0},
    )
    # Verify CLI helper fetches realized fundingHistory across crossed :00 boundary
    cli_ma = _load_cli_module("scripts/analytics/run_hl_micro_alpha_paper_tick.py", "run_hl_ma_settled_test")
    monkeypatch.setattr(
        cli_ma.sparb,
        "fetch_settled_funding_sum",
        lambda _client, _coins, _start, _end: {"PENDLE": 0.0008, "BTC": 0.0002},
    )
    settled_map = cli_ma._fetch_settled_funding_bps_for_open_positions(ma_dir, now_ms=t_1203)
    assert settled_map == pytest.approx({"PENDLE": 8.0, "BTC": 2.0})

    # At 12:03 UTC, live metaAndAssetCtxs funding has reset/flipped to -5.0 bps on PENDLE and 0.0 on BTC,
    # yet realized :00 settlement (+8.0 bps primary = +$3.20, +2.0 bps long BTC hedge = -$0.80, fees = -$1.20 -> +$1.20) is credited!
    r_close = mapaper.run_micro_alpha_paper_tick(
        state_dir=ma_dir,
        cfg=ma_cfg,
        now_ms=t_1203,
        snapshot=snap_ma,
        live_marks={"PENDLE": 5.0, "BTC": 90_000.0},
        live_funding_hourly_bps={"PENDLE": -5.0, "BTC": 0.0},
        settled_funding_hourly_bps=settled_map,
    )
    tr_c = [t for t in r_close["trades"] if t["action"] == "SETTLEMENT_CLOSE"][0]
    assert tr_c["net_pnl_usd"] == pytest.approx(1.20, abs=0.02)

    # 4. Dynamic HLP yield floor also applies to idle-sleeve sweeps when Tier-0 (15%) > HLP (5%)!
    w_sweep_floor = ap.compute_autopilot_target_weights(
        {
            "cross_dex_paper": {
                "active": True,
                "equity_usd": 100_000.0,
                "starting_capital_usd": 100_000.0,
                "positions_count": 1,
                "deployed_frac": 0.10,
                "returns": [0.0005] * 10,
                "returns_dt_hours": [24.0] * 10,
            },
            "tier0_lending_reserve": {"active": True, "apr_pct": 15.0},
            "hlp_savings_reserve": {"active": True, "apr_pct": 5.0},
        },
        cta_active=False,
        cfg=ap.AutopilotConfig(
            enable_idle_sleeve_hlp_sweep=True,
            enable_idle_sleeve_lending_sweep=True,
            enable_dynamic_reserve_yield_floor=True,
        ),
    )
    assert w_sweep_floor["hlp_savings_reserve"] == pytest.approx(0.0, abs=1e-6)

    # 5. Attribution reconciliation compares merged sleeve totals (retaining non-reconstructed crisis_cta PnL)!
    import json

    from hl_quant import hl_telemetry_diagnostics as td

    ap_root = tmp_path / "ap_reconcile"
    (ap_root / "hl_autopilot").mkdir(parents=True, exist_ok=True)
    (ap_root / "hl_autopilot" / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 250_000.0,
                "gross_equity_usd": 250_200.0,
                "net_equity_usd": 250_200.0,
                "cum_rebalance_cost_usd": 0.0,
                "cum_mgmt_fee_usd": 0.0,
                "cum_perf_fee_crystallized_usd": 0.0,
                "accrued_perf_fee_usd": 0.0,
                "sleeve_pnl_backfill_v1": True,
                "target_weights": {"crisis_cta": 0.20, "spot_perp_paper": 0.30, "tier0_lending_reserve": 0.50},
                "sleeve_allocations_usd": {"crisis_cta": 50_000.0, "spot_perp_paper": 75_000.0, "tier0_lending_reserve": 125_000.0},
                "sleeve_cum_pnl_usd": {"crisis_cta": 100.0, "spot_perp_paper": 90.0},
            }
        ),
        encoding="utf-8",
    )
    from hl_quant.diagnostics.telemetry.attribution_report import sleeves as td_sleeves

    # Patch the module that calls it: the facades only re-export the binding.
    rebuilt: list[bool] = []
    monkeypatch.setattr(
        td_sleeves,
        "_reconstruct_historical_sleeve_pnl",
        lambda *_a, **_kw: rebuilt.append(True) or {"spot_perp_paper": 200.0},
    )
    attr_doc = td.build_autopilot_attribution_payload(ap_root)
    assert rebuilt, "the rejected reconstruction was never computed"
    # Retaining crisis_cta=$100 + reconstructed spot_perp=$200 would worsen residual from +$10 to -$100 -> rejected!
    assert attr_doc["unattributed_pnl_usd"] == pytest.approx(10.0, abs=0.05)


