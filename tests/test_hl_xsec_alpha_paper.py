"""Regression & walk-forward causality tests for HyperCore Ultra-Liquid Cross-Sectional Alpha (PR #125)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_autopilot as ap
from hl_quant import hl_telemetry_diagnostics as diag
from hl_quant import hl_xsec_alpha_paper as xsec
from hl_quant import scheduler
from hl_quant.api import app as api_app


def _make_synthetic_market(
    *,
    now_ms: int,
    n_hours: int = 200,
    seed: int = 42,
    shock_last_24h: dict[str, float] | None = None,
    funding_shock_last_8h: dict[str, float] | None = None,
) -> tuple[dict[str, dict], dict[str, list[dict]], dict[str, list[dict]]]:
    rng = np.random.default_rng(seed)
    hour_ms = 3_600_000
    base_hour = ((now_ms // hour_ms) - n_hours) * hour_ms
    coins = ["BTC", "ETH", "SOL", "HYPE", "LINK", "AAVE", "SUI", "DOGE", "XRP", "BNB", "NEAR", "ZEC"]
    true_betas = {
        "BTC": 1.0,
        "ETH": 1.15,
        "SOL": 1.35,
        "HYPE": 1.40,
        "LINK": 1.25,
        "AAVE": 1.20,
        "SUI": 1.50,
        "DOGE": 1.30,
        "XRP": 0.90,
        "BNB": 0.85,
        "NEAR": 1.45,
        "ZEC": 0.95,
    }
    btc_r = rng.normal(0.0, 0.006, size=n_hours)
    shocks = shock_last_24h or {}
    f_shocks = funding_shock_last_8h or {}

    live_ctxs: dict[str, dict] = {}
    candles_by_coin: dict[str, list[dict]] = {}
    funding_by_coin: dict[str, list[dict]] = {}

    for coin in coins:
        b = true_betas[coin]
        idio = rng.normal(0.0, 0.005, size=n_hours) if coin != "BTC" else np.zeros(n_hours)
        rets = b * btc_r + idio
        if coin in shocks:
            rets[-24:] += shocks[coin] / 24.0
        px = 100.0 * np.exp(np.cumsum(rets))
        bars = []
        f_rows = []
        for i in range(n_hours):
            t_o = base_hour + i * hour_ms
            bars.append({"t": t_o, "T": t_o + hour_ms - 1, "c": float(px[i])})
            fr = 0.0000125 + (f_shocks.get(coin, 0.0) if i >= n_hours - 8 else 0.0)
            pr = 0.0001 + (f_shocks.get(coin, 0.0) * 10.0 if i >= n_hours - 4 else 0.0)
            f_rows.append({"time": t_o + hour_ms, "fundingRate": fr, "premium": pr})
        candles_by_coin[coin] = bars
        funding_by_coin[coin] = f_rows
        live_ctxs[coin] = {
            "mark_px": float(px[-1]),
            "oracle_px": float(px[-1]),
            "oi_usd": 50_000_000.0 if coin != "BTC" else 2_000_000_000.0,
            "day_vol_usd": 40_000_000.0 if coin != "BTC" else 5_000_000_000.0,
            "funding_hourly": float(f_rows[-1]["fundingRate"]),
            "impact_spread_bps": 4.0,
        }
    return live_ctxs, candles_by_coin, funding_by_coin


def test_xsec_signal_neutrality_causality_and_universe_filters() -> None:
    """Signal is dollar-neutral, BTC-beta-neutral, respects ultra-liquid filters, and ignores future/in-progress bars."""
    t0 = 1_796_256_000_000  # exact UTC hour
    ctxs, candles, funding = _make_synthetic_market(
        now_ms=t0,
        shock_last_24h={"SOL": +0.18, "HYPE": +0.14, "SUI": -0.16, "NEAR": -0.12},
        funding_shock_last_8h={"SOL": +0.0005, "SUI": -0.0004},
    )
    # Add an illiquid microcap (post-JELLY hygiene) & a wide-impact coin -> MUST be excluded!
    ctxs["JELLY"] = {
        "mark_px": 1.0,
        "oracle_px": 1.0,
        "oi_usd": 1_500_000.0,
        "day_vol_usd": 2_000_000.0,
        "funding_hourly": 0.001,
        "impact_spread_bps": 4.0,
    }
    ctxs["WIDECOIN"] = {
        "mark_px": 10.0,
        "oracle_px": 10.0,
        "oi_usd": 25_000_000.0,
        "day_vol_usd": 20_000_000.0,
        "funding_hourly": 0.0001,
        "impact_spread_bps": 25.0,
    }
    candles["JELLY"] = candles["SOL"]
    candles["WIDECOIN"] = candles["SOL"]

    cfg = xsec.XSecAlphaConfig(target_gross_leverage=1.5, max_single_coin_weight=0.25)
    weights, meta = xsec.compute_xsec_target_weights(
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
        now_ms=t0,
        cfg=cfg,
    )
    assert "JELLY" not in weights
    assert "WIDECOIN" not in weights
    assert meta["rejected"]["JELLY"].startswith("oi<")
    assert meta["rejected"]["WIDECOIN"].startswith("impact>")

    # Reversal direction: strong 24h winners (SOL, HYPE) are SHORT; oversold (SUI, NEAR) are LONG!
    assert weights["SOL"] < 0.0
    assert weights["HYPE"] < 0.0
    assert weights["SUI"] > 0.0
    assert weights["NEAR"] > 0.0

    # Strict dollar neutrality, BTC-beta neutrality, gross leverage, and per-coin weight cap!
    assert abs(meta["net_dollar_exposure"]) < 1e-4
    assert abs(meta["net_btc_beta"]) < 0.03
    assert meta["gross_leverage"] == pytest.approx(1.5, abs=0.05)
    assert all(abs(w) <= cfg.max_single_coin_weight + 1e-4 for w in weights.values())

    # Causality check: appending an in-progress bar beyond now_ms MUST NOT change weights!
    candles_future = {k: list(v) for k, v in candles.items()}
    candles_future["SOL"].append({"t": t0, "T": t0 + 3_600_000 - 1, "c": 999.0})
    weights_future, _ = xsec.compute_xsec_target_weights(
        live_ctxs=ctxs,
        candles_by_coin=candles_future,
        funding_by_coin=funding,
        now_ms=t0 + 10_000,  # mid-hour: bar [t0, t0+1h) is STILL in-progress!
        cfg=cfg,
    )
    assert weights_future == pytest.approx(weights, abs=1e-6)


def test_xsec_paper_tick_lifecycle_funding_rebalance_cadence_and_dd_halt(tmp_path: Path) -> None:
    """Paper sleeve accrues hourly MTM & funding cleanly with zero non-rebalance churn, respects DD halt, and wires Autopilot/API."""
    t0 = 1_796_256_000_000
    ctxs, candles, funding = _make_synthetic_market(
        now_ms=t0,
        shock_last_24h={"SOL": +0.18, "HYPE": +0.14, "SUI": -0.16, "NEAR": -0.12},
    )
    s_dir = tmp_path / "hl_xsec_alpha_paper"
    cfg = xsec.XSecAlphaConfig(
        starting_capital_usd=50_000.0,
        target_gross_leverage=1.5,
        rebalance_interval_hours=12.0,
        idle_cash_lending_apr_pct=6.0,
        min_tick_interval_ms=60_000,
    )

    # Tick 0: initial bootstrap rebalance opens balanced long/short basket
    r0 = xsec.run_xsec_alpha_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=t0,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
    )
    assert r0["skipped"] is False
    assert r0["tick"]["did_rebalance"] is True
    assert r0["summary"]["open_positions"] >= 8
    assert r0["summary"]["gross_leverage"] == pytest.approx(1.5, abs=0.1)
    assert r0["tick"]["tick_costs_usd"] > 0.0
    assert (s_dir / "state.json").is_file()
    assert (s_dir / "ticks.parquet").is_file()
    assert (s_dir / "trades.parquet").is_file()

    # Tick 1 (+1h, NOT a rebalance hour): mean reversion occurs (SOL drops 3%, SUI rallies 3%) -> ZERO fees, positive MTM!
    t1 = t0 + 3_600_000
    ctxs1 = {k: dict(v) for k, v in ctxs.items()}
    ctxs1["SOL"]["mark_px"] *= 0.97
    ctxs1["HYPE"]["mark_px"] *= 0.98
    ctxs1["SUI"]["mark_px"] *= 1.03
    ctxs1["NEAR"]["mark_px"] *= 1.02
    r1 = xsec.run_xsec_alpha_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=t1,
        live_ctxs=ctxs1,
        candles_by_coin=candles,
        funding_by_coin=funding,
    )
    assert r1["tick"]["did_rebalance"] is False
    assert r1["tick"]["tick_costs_usd"] == 0.0
    assert r1["tick"]["tick_price_pnl_usd"] > 0.0
    assert r1["tick"]["tick_reserve_yield_usd"] > 0.0
    assert r1["summary"]["equity_usd"] > r0["summary"]["equity_usd"]

    # Tick 2 (+12h, scheduled rebalance with inverted shocks): flips positions cleanly & records CLOSED trades + timelines!
    t2 = t0 + 12 * 3_600_000
    ctxs2, candles2, funding2 = _make_synthetic_market(
        now_ms=t2,
        seed=99,
        shock_last_24h={"SOL": -0.20, "HYPE": -0.16, "SUI": +0.18, "NEAR": +0.15},
    )
    # Keep marks close to t1 to stay well inside 8% NAV sanity guard
    for k in ctxs2:
        ctxs2[k]["mark_px"] = ctxs1[k]["mark_px"]
    r2 = xsec.run_xsec_alpha_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=t2,
        live_ctxs=ctxs2,
        candles_by_coin=candles2,
        funding_by_coin=funding2,
    )
    assert r2["tick"]["did_rebalance"] is True
    assert r2["summary"]["rebalance_count"] == 2
    assert r2["summary"]["closed_trades_count"] >= 1
    tr_df = pd.read_parquet(s_dir / "trades.parquet")
    assert "CLOSE" in tr_df["action"].tolist()
    assert (s_dir / "trade_timelines.json").is_file()

    # Telemetry extraction & Autopilot discovery & API SLA registration
    closed_rows, open_rows = diag._extract_strategy_trades(tmp_path, strategy="xsec_alpha_paper")
    assert len(closed_rows) >= 1
    assert len(open_rows) >= 8

    sleeves = ap.collect_desk_sleeve_metrics(tmp_path)
    assert "xsec_alpha_paper" in sleeves
    assert sleeves["xsec_alpha_paper"]["active"] is True
    assert sleeves["xsec_alpha_paper"]["positions_count"] >= 8

    weights_ap = ap.compute_autopilot_target_weights(sleeves, cfg=ap.AutopilotConfig(max_xsec_alpha_weight=0.25))
    assert 0.0 < weights_ap["xsec_alpha_paper"] <= 0.25 + 1e-6

    assert api_app.ARTIFACT_SLA_MINUTES["xsec_alpha_paper"] == 180
    assert api_app.ARTIFACT_FILES["xsec_alpha_paper"] == "hl_xsec_alpha_paper/state.json"
    jobs = {j.name: j for j in scheduler.build_job_specs()}
    assert "xsec_alpha_paper" in jobs

    # Verify DD halt flattens portfolio cleanly when equity drops >= dd_halt_entries_pct
    st_path = s_dir / "state.json"
    st_doc = json.loads(st_path.read_text(encoding="utf-8"))
    st_doc["hwm_equity_usd"] = st_doc["equity_usd"] * 1.20  # 16.7% drawdown > 12% halt!
    st_path.write_text(json.dumps(st_doc), encoding="utf-8")
    r3 = xsec.run_xsec_alpha_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=t2 + 12 * 3_600_000,
        live_ctxs=ctxs2,
        candles_by_coin=candles2,
        funding_by_coin=funding2,
    )
    assert r3["summary"]["open_positions"] == 0
    assert math.isfinite(r3["summary"]["equity_usd"])


def test_btc_history_required_when_beta_neutralize_enabled(tmp_path: Path) -> None:
    now_ms = 1_796_500_000_000
    ctxs, candles, funding = _make_synthetic_market(now_ms=now_ms, n_hours=190)
    candles_no_btc = {k: v for k, v in candles.items() if k != "BTC"}
    cfg = xsec.XSecAlphaConfig(btc_beta_neutralize=True, min_active_coins=8)

    weights, meta = xsec.compute_xsec_target_weights(
        live_ctxs=ctxs,
        candles_by_coin=candles_no_btc,
        funding_by_coin=funding,
        now_ms=now_ms,
        cfg=cfg,
    )
    assert weights == {}
    assert meta["reason"] == "btc_history_unavailable"

    s_dir = tmp_path / "hl_xsec_alpha_paper"
    res = xsec.run_xsec_alpha_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=now_ms,
        live_ctxs=ctxs,
        candles_by_coin=candles_no_btc,
        funding_by_coin=funding,
    )
    assert res["tick"]["did_rebalance"] is False
    assert res["summary"]["open_positions"] == 0


def test_realized_funding_history_accrual_not_snapshot_override(tmp_path: Path) -> None:
    # Constant $10,000 long, two realized settlements at +0.001, current snapshot rate -0.001 -> must debit -$20!
    h_ms = 3_600_000
    t0 = 499_000 * h_ms + 30 * 60_000  # 09:30
    t1 = 499_002 * h_ms + 30 * 60_000  # 11:30 (crosses 10:00 and 11:00 settlements)
    s_dir = tmp_path / "hl_xsec_alpha_paper"
    s_dir.mkdir(parents=True, exist_ok=True)
    init_state = {
        "starting_capital_usd": 50_000.0,
        "equity_usd": 50_000.0,
        "hwm_equity_usd": 50_000.0,
        "last_tick_ms": t0,
        "last_rebalance_ms": t0,
        "positions": {
            "ETH": {
                "coin": "ETH",
                "side": "long",
                "qty": 5.0,
                "entry_px": 2000.0,
                "last_mark_px": 2000.0,
                "notional_usd": 10_000.0,
                "signed_notional_usd": 10_000.0,
                "margin_locked_usd": 3333.33,
                "opened_ms": t0,
                "last_accrual_ms": t0,
                "hours_held": 0.0,
                "cum_cost_usd": 0.0,
                "cum_funding_usd": 0.0,
                "cum_price_pnl_usd": 0.0,
                "net_pnl_usd": 0.0,
                "btc_beta": 1.1,
            }
        },
    }
    (s_dir / "state.json").write_text(json.dumps(init_state), encoding="utf-8")

    live_ctxs = {
        "ETH": {
            "mark_px": 2000.0,
            "oracle_px": 2000.0,
            "oi_usd": 50_000_000.0,
            "day_vol_usd": 50_000_000.0,
            "funding_hourly": -0.001,
            "impact_spread_bps": 2.0,
        }
    }
    fund_hist = {
        "ETH": [
            {"time": 499_001 * h_ms, "fundingRate": "0.001", "premium": "0.001"},
            {"time": 499_002 * h_ms, "fundingRate": "0.001", "premium": "0.001"},
        ]
    }
    cfg = xsec.XSecAlphaConfig(rebalance_interval_hours=12, idle_cash_lending_apr_pct=0.0)
    res = xsec.run_xsec_alpha_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=t1,
        live_ctxs=live_ctxs,
        candles_by_coin={},
        funding_by_coin=fund_hist,
    )
    assert res["tick"]["tick_funding_usd"] == pytest.approx(-20.0, abs=1e-4)
    assert res["state"]["positions"]["ETH"]["cum_funding_usd"] == pytest.approx(-20.0, abs=1e-4)
    assert res["state"]["positions"]["ETH"]["margin_locked_usd"] == pytest.approx(3333.33, abs=0.05)


def test_xsec_margin_headroom_and_neutrality_audit(tmp_path: Path) -> None:
    from hl_quant import hl_analytics_risk as ar

    s_dir = tmp_path / "hl_xsec_alpha_paper"
    s_dir.mkdir(parents=True, exist_ok=True)
    # Test legacy state without per-position margin_locked_usd and without net_delta_pct
    st_legacy = {
        "equity_usd": 50_000.0,
        "starting_capital_usd": 50_000.0,
        "gross_notional_usd": 75_000.0,
        "margin_locked_usd": 25_000.0,
        "net_dollar_exposure_usd": 3_000.0,
        "net_btc_beta": 0.04,
        "last_tick_ms": 1_796_500_000_000,
        "positions": {
            "ETH": {"coin": "ETH", "side": "long", "notional_usd": 39_000.0, "signed_notional_usd": 39_000.0},
            "SOL": {"coin": "SOL", "side": "short", "notional_usd": 36_000.0, "signed_notional_usd": -36_000.0},
        },
    }
    (s_dir / "state.json").write_text(json.dumps(st_legacy), encoding="utf-8")
    pd.DataFrame(
        [
            {
                "ts_ms": 1_796_496_400_000,
                "equity_usd": 50_000.0,
                "gross_leverage": 1.5,
                "net_dollar_exposure_usd": 4_000.0,
                "net_delta_pct": 8.0,
            },
            {
                "ts_ms": 1_796_500_000_000,
                "equity_usd": 50_000.0,
                "gross_leverage": 1.5,
                "net_dollar_exposure_usd": 3_000.0,
                "net_delta_pct": 6.0,
            },
        ]
    ).to_parquet(s_dir / "ticks.parquet", index=False)

    headroom = diag._compute_venue_margin_headroom(tmp_path, overview=None)
    assert headroom["hyperliquid"] == pytest.approx(50.0, abs=0.01)

    risk_exp = ar.build_consolidated_risk_exposure(tmp_path)
    xs_lev_row = next((r for r in risk_exp["leverage_by_strategy"] if r["id"] == "xsec_alpha_paper"), None)
    assert xs_lev_row is not None
    assert xs_lev_row["net_exposure_pct"] == pytest.approx(6.0, abs=0.01)

    audit = ar._compute_row_neutrality_audit(
        tmp_path,
        "xsec_alpha_paper",
        {"equity_usd": 50_000.0},
        net_exposure_pct=xs_lev_row["net_exposure_pct"],
    )
    assert audit["max_net_directional_pct_nav"] == pytest.approx(8.0, abs=0.01)
    assert audit["max_net_directional_usd_24h"] == pytest.approx(4_000.0, abs=1.0)
    assert audit["realized_beta_btc"] == pytest.approx(0.04, abs=1e-4)


def test_missing_impact_spread_is_rejected_not_zero() -> None:
    import httpx

    now_ms = 1_796_500_000_000
    ctxs, candles, funding = _make_synthetic_market(now_ms=now_ms, n_hours=190)
    # Remove impact_spread_bps on SOL -> must be rejected rather than treated as 0.0 bps
    ctxs["SOL"]["impact_spread_bps"] = None
    cfg = xsec.XSecAlphaConfig(min_active_coins=8)
    weights, meta = xsec.compute_xsec_target_weights(
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
        now_ms=now_ms,
        cfg=cfg,
    )
    assert "SOL" not in weights
    assert meta["rejected"].get("SOL") == "missing_impact_spread"

    # Verify live parser preserves None sentinel when impactPxs is null/absent
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if body.get("type") == "metaAndAssetCtxs":
            return httpx.Response(
                200,
                json=[
                    {"universe": [{"name": "BTC"}, {"name": "NOIMP"}]},
                    [
                        {"markPx": "100000", "oraclePx": "100000", "openInterest": "1000", "dayNtlVlm": "50000000", "funding": "0.0001", "impactPxs": ["99990", "100010"]},
                        {"markPx": "10", "oraclePx": "10", "openInterest": "2000000", "dayNtlVlm": "20000000", "funding": "0.0", "impactPxs": None},
                    ],
                ],
            )
        return httpx.Response(200, json=[])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        parsed_ctxs, _, _ = xsec.fetch_xsec_live_inputs(client, now_ms=now_ms, cfg=cfg)
    assert parsed_ctxs["BTC"]["impact_spread_bps"] == pytest.approx(2.0, abs=0.01)
    assert parsed_ctxs["NOIMP"]["impact_spread_bps"] is None


def test_xsec_readiness_includes_price_pnl(tmp_path: Path) -> None:
    from hl_quant import hl_analytics_risk as ar

    s_dir = tmp_path / "hl_xsec_alpha_paper"
    s_dir.mkdir(parents=True, exist_ok=True)
    (s_dir / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 51_000.0,
                "starting_capital_usd": 50_000.0,
                "cum_price_pnl_usd": 1_200.0,
                "cum_funding_usd": 0.0,
                "cum_costs_usd": 200.0,
                "net_delta_pct": 0.5,
                "ex_ante_beta_btc": 0.01,
            }
        ),
        encoding="utf-8",
    )
    rd, _cap = ar.compute_strategy_readiness_and_capacity(
        tmp_path,
        {
            "id": "xsec_alpha_paper",
            "days_tracked": 20,
            "sharpe_net": 2.2,
            "max_dd_net_pct": 3.0,
            "share_price_net": 1.02,
            "net_returns": {"all_time": 2.0},
        },
        btc_exposure={"beta": 0.02, "r2_pct": 1.0},
    )
    assert rd["axes_explain"]["payback"]["formula"] == "xsec_alpha_gross_gain_over_costs"
    assert rd["axes_explain"]["payback"]["gross_over_cost_ratio"] == pytest.approx(6.0, abs=0.01)
    assert rd["axes_explain"]["payback"]["score"] == pytest.approx(100.0, abs=0.01)
    assert rd["axes_explain"]["execution"]["score"] == pytest.approx(100.0, abs=0.01)


def test_single_coin_weight_cap_is_strictly_honored() -> None:
    # 8 eligible coins, target_gross=1.5, max_single_coin_weight=0.10 -> every weight <= 0.10 and gross <= 0.80
    raw = {f"C{i}": (1.0 if i % 2 == 0 else -1.0) * (i + 1) for i in range(8)}
    betas = {f"C{i}": 0.8 + 0.1 * i for i in range(8)}
    out = xsec._project_dollar_and_beta_neutral(
        raw,
        betas,
        target_gross=1.5,
        max_single_weight=0.10,
        btc_beta_neutralize=True,
        allow_btc_hedge=False,
    )
    assert out
    assert max(abs(w) for w in out.values()) <= 0.10 + 1e-9
    assert sum(abs(w) for w in out.values()) <= 0.80 + 1e-9
    assert abs(sum(out.values())) < 1e-6


def test_xsec_open_trade_extraction_and_cross_sleeve_netting(tmp_path: Path) -> None:
    from hl_quant import hl_portfolio_netting as pnet

    xs_dir = tmp_path / "hl_xsec_alpha_paper"
    xs_dir.mkdir(parents=True, exist_ok=True)
    (xs_dir / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 50_000.0,
                "starting_capital_usd": 50_000.0,
                "positions": {
                    "ETH": {
                        "coin": "ETH",
                        "side": "long",
                        "notional_usd": 10_000.0,
                        "signed_notional_usd": 10_000.0,
                        "cum_price_pnl_usd": 1_200.0,
                        "cum_funding_usd": 0.0,
                        "cum_cost_usd": 10.0,
                        "net_pnl_usd": 1_190.0,
                        "hours_held": 6.0,
                        "opened_ms": 1_796_500_000_000,
                    },
                    "SOL": {
                        "coin": "SOL",
                        "side": "short",
                        "notional_usd": 10_000.0,
                        "signed_notional_usd": -10_000.0,
                        "cum_price_pnl_usd": 50.0,
                        "cum_funding_usd": 0.0,
                        "cum_cost_usd": 10.0,
                        "net_pnl_usd": 40.0,
                        "hours_held": 6.0,
                        "opened_ms": 1_796_500_000_000,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True, exist_ok=True)
    (sp_dir / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 50_000.0,
                "positions": {
                    "ETH": {"base_symbol": "ETH", "perp_notional_usd": 10_000.0},
                },
            }
        ),
        encoding="utf-8",
    )

    _, open_rows = diag._extract_strategy_trades(tmp_path, strategy="xsec_alpha_paper")
    eth_row = next(r for r in open_rows if r["pair"] == "ETH")
    assert eth_row["basis_pnl_usd"] == pytest.approx(1_200.0, abs=0.01)
    assert eth_row["gross_alpha_usd"] == pytest.approx(1_200.0, abs=0.01)
    assert eth_row["net_pnl_usd"] == pytest.approx(1_190.0, abs=0.01)
    assert eth_row["live_health"]["payback_progress_pct"] == pytest.approx(100.0, abs=0.01)

    # Cross-sleeve netting: XSec +10k ETH, -10k SOL vs Spot+Perp -10k ETH -> ETH nets to 0, net_delta_vector={"SOL": -10000}
    snap = pnet.build_autopilot_netting_snapshot(
        tmp_path,
        {"sleeve_allocations_usd": {"xsec_alpha_paper": 50_000.0, "spot_perp_paper": 50_000.0}},
    )
    assert snap["net_delta_vector"] == {"SOL": -10_000.0}
    assert snap["netted_offset_usd"] == pytest.approx(20_000.0, abs=0.01)

    flow = pnet.compute_rebalance_flow_netting(
        tmp_path,
        prev_alloc_usd={"xsec_alpha_paper": 0.0, "spot_perp_paper": 0.0},
        target_alloc_usd={"xsec_alpha_paper": 50_000.0, "spot_perp_paper": 50_000.0},
        est_fee_bps=5.0,
    )
    assert flow["net_delta_vector"] == {"SOL": -10_000.0}
    assert flow["estimated_fee_savings_usd"] == pytest.approx(5.0, abs=0.01)


def test_gappy_signal_window_rejected_by_timestamp_and_zero_gross_flattens(tmp_path: Path) -> None:
    now_ms = 1_796_500_000_000
    ctxs, candles, funding = _make_synthetic_market(now_ms=now_ms, n_hours=190)
    # Remove the exact 24h-ago candle (plus 5 neighbors) from SOL so candle-count indexing would read 30h ago
    sol_bars = list(candles["SOL"])
    t_last_sol = sol_bars[-1]["t"]
    drop_ts = {t_last_sol - k * 3_600_000 for k in range(20, 26)}
    candles_gappy = dict(candles)
    candles_gappy["SOL"] = [b for b in sol_bars if b["t"] not in drop_ts]

    cfg = xsec.XSecAlphaConfig(min_active_coins=8, target_gross_leverage=1.5)
    weights, meta = xsec.compute_xsec_target_weights(
        live_ctxs=ctxs,
        candles_by_coin=candles_gappy,
        funding_by_coin=funding,
        now_ms=now_ms,
        cfg=cfg,
    )
    assert "SOL" not in weights
    assert meta["rejected"].get("SOL") == "gappy_signal_window"

    # Open a live basket, then set target_gross_leverage=0 -> must intentionally flatten all positions
    s_dir = tmp_path / "hl_xsec_alpha_paper"
    r_open = xsec.run_xsec_alpha_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=now_ms,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
    )
    assert r_open["summary"]["open_positions"] >= 8

    cfg_zero = xsec.XSecAlphaConfig(min_active_coins=8, target_gross_leverage=0.0)
    r_flat = xsec.run_xsec_alpha_paper_tick(
        state_dir=s_dir,
        cfg=cfg_zero,
        now_ms=now_ms + 3_600_000,
        live_ctxs=ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding,
        force_rebalance=True,
    )
    assert r_flat["tick"]["did_rebalance"] is True
    assert r_flat["summary"]["open_positions"] == 0
    assert r_flat["summary"]["gross_notional_usd"] == 0.0
    assert all(tr["exit_reason"] == "zero_target_gross" for tr in r_flat["trades"] if tr["action"] == "CLOSE")


def test_stale_endpoint_rejected_oi_neutral_projection_detail_loader_and_metrics(tmp_path: Path) -> None:
    from hl_quant import hl_strategy_updates as su
    from hl_quant import metrics as m_mod

    now_ms = 1_796_500_000_000
    ctxs, candles, funding = _make_synthetic_market(now_ms=now_ms, n_hours=190)

    # 1. Removing ETH's last 6 candles makes its endpoint stale -> must reject ETH instead of trading stale signal
    candles_stale_eth = dict(candles)
    candles_stale_eth["ETH"] = list(candles["ETH"][:-6])
    cfg = xsec.XSecAlphaConfig(min_active_coins=8, target_gross_leverage=1.5)
    weights_st, meta_st = xsec.compute_xsec_target_weights(
        live_ctxs=ctxs,
        candles_by_coin=candles_stale_eth,
        funding_by_coin=funding,
        now_ms=now_ms,
        cfg=cfg,
    )
    assert "ETH" not in weights_st
    assert meta_st["rejected"].get("ETH") == "stale_candle_endpoint"

    # 2. Binding 1%-of-OI limit at $1M equity must be incorporated inside projection, preserving neutrality
    ctxs_tight_oi = {k: dict(v) for k, v in ctxs.items()}
    ctxs_tight_oi["ETH"]["oi_usd"] = 10_000_000.0  # 1% OI = $100k = 10% weight cap on $1M equity
    cfg_big = xsec.XSecAlphaConfig(
        starting_capital_usd=1_000_000.0,
        min_active_coins=8,
        target_gross_leverage=1.5,
        max_single_coin_weight=0.20,
        max_coin_oi_share=0.01,
    )
    s_dir = tmp_path / "hl_xsec_alpha_paper"
    res = xsec.run_xsec_alpha_paper_tick(
        state_dir=s_dir,
        cfg=cfg_big,
        now_ms=now_ms,
        live_ctxs=ctxs_tight_oi,
        candles_by_coin=candles,
        funding_by_coin=funding,
    )
    assert res["summary"]["open_positions"] >= 8
    eth_pos = res["state"]["positions"].get("ETH")
    if eth_pos is not None:
        assert float(eth_pos["notional_usd"]) <= 100_000.0 + 1.0
    assert abs(res["state"]["net_dollar_exposure_usd"]) / res["state"]["equity_usd"] < 0.01
    assert abs(res["state"]["net_btc_beta"]) < 0.01

    # 3. Strategy detail loader returns non-empty positions and mandate for xsec_alpha_paper
    detail = su.build_strategy_detail_payload(tmp_path, "xsec_alpha_paper")
    assert detail is not None
    assert len(detail["positions"]) == res["summary"]["open_positions"]
    assert detail["mandate"].get("max_leverage")

    # 4. OpenMetrics emits Grafana core-compatible category="Market Neutral"
    text = m_mod.render_prometheus_metrics({"xsec_alpha_paper": res["state"]}, analytics={})
    assert 'strategy="xsec_alpha_paper",category="Market Neutral"' in text


def test_nav_guard_rejects_opposite_direction_outlier_and_restarts_confirmation(tmp_path: Path) -> None:
    s_dir = tmp_path / "hl_xsec_alpha_paper"
    s_dir.mkdir(parents=True, exist_ok=True)
    t0 = 1_796_500_000_000
    (s_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 50_000.0,
                "equity_usd": 50_000.0,
                "hwm_equity_usd": 50_000.0,
                "last_tick_ms": t0,
                "last_rebalance_ms": t0,
                "positions": {
                    "ETH": {
                        "coin": "ETH",
                        "side": "long",
                        "qty": 500.0,
                        "entry_px": 100.0,
                        "last_mark_px": 100.0,
                        "notional_usd": 50_000.0,
                        "signed_notional_usd": 50_000.0,
                        "margin_locked_usd": 16_666.67,
                        "opened_ms": t0,
                        "last_accrual_ms": t0,
                        "hours_held": 0.0,
                        "cum_cost_usd": 0.0,
                        "cum_funding_usd": 0.0,
                        "cum_price_pnl_usd": 0.0,
                        "net_pnl_usd": 0.0,
                        "btc_beta": 1.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    cfg = xsec.XSecAlphaConfig(
        max_tick_nav_jump_pct=8.0,
        rebalance_interval_hours=24,
        idle_cash_lending_apr_pct=0.0,
        per_coin_stop_loss_bps=0.0,  # isolate 2-stage NAV guard confirmation without per-coin stop-loss exit fees
    )

    def _ctx(px: float) -> dict[str, dict]:
        return {
            "ETH": {
                "mark_px": px,
                "oracle_px": px,
                "oi_usd": 50_000_000.0,
                "day_vol_usd": 50_000_000.0,
                "funding_hourly": 0.0,
                "impact_spread_bps": 2.0,
            }
        }

    # Tick 1: +10% jump (100 -> 110) triggers NAV guard and sets pending_ret_pct = +10%
    r1 = xsec.run_xsec_alpha_paper_tick(
        state_dir=s_dir, cfg=cfg, now_ms=t0 + 3_600_000, live_ctxs=_ctx(110.0), candles_by_coin={}
    )
    assert r1["tick"]["nav_guard_triggered"] is True
    assert r1["state"]["equity_usd"] == pytest.approx(50_000.0)
    assert r1["state"]["nav_guard_pending_ret_pct"] == pytest.approx(10.0, abs=0.01)

    # Tick 2 (1h later): opposite -10% outlier (100 -> 90) MUST NOT be accepted; restarts confirmation!
    r2 = xsec.run_xsec_alpha_paper_tick(
        state_dir=s_dir, cfg=cfg, now_ms=t0 + 2 * 3_600_000, live_ctxs=_ctx(90.0), candles_by_coin={}
    )
    assert r2["tick"]["nav_guard_triggered"] is True
    assert r2["state"]["equity_usd"] == pytest.approx(50_000.0)
    assert r2["state"]["nav_guard_pending_ret_pct"] == pytest.approx(-10.0, abs=0.01)
    assert r2["state"]["nav_guard_pending_ms"] == t0 + 2 * 3_600_000

    # Tick 3 (1h later): consistent -10% jump (100 -> 90) confirms and applies cleanly!
    r3 = xsec.run_xsec_alpha_paper_tick(
        state_dir=s_dir, cfg=cfg, now_ms=t0 + 3 * 3_600_000, live_ctxs=_ctx(90.0), candles_by_coin={}
    )
    assert r3["tick"]["nav_guard_triggered"] is False
    assert r3["state"]["equity_usd"] == pytest.approx(45_000.0, abs=1.0)
    assert "nav_guard_pending_ms" not in r3["state"]


def test_late_funding_is_booked_once_at_original_notional_after_close(tmp_path):
    from hl_quant.apps.xsec.valuation import mark_portfolio

    h = 3600000
    start = 500000 * h
    state = {"equity_usd": 100000.0, "positions": {"ETH": {"entry_px": 100, "last_mark_px": 100,
             "qty": 1, "opened_ms": start, "last_accrual_ms": start}}}
    data = dict(state_dir=tmp_path, state=state, dt_cap_h=24, cfg=xsec.XSecAlphaConfig(), candles={},
                precomputed_betas={}, ctxs={"ETH": {"mark_px": 100, "funding_hourly": .09}})
    missing = mark_portfolio(ts_ms=start+h, prev_ms=start, fund_hist={}, **data)
    assert missing.tick_funding_pnl == 0
    assert state["funding_unconfirmed_count"] == 1
    assert state["funding_estimate_pending_usd"] == -9
    state["positions"] = {}
    rows = [{"time": start+h, "fundingRate": .02}] * 2
    for i, amount in [(2, -2), (3, 0)]:
        tick = mark_portfolio(ts_ms=start+i*h, prev_ms=start+(i-1)*h, fund_hist={"ETH": rows}, **data)
        assert tick.tick_funding_pnl == amount
        assert state["funding_unconfirmed_count"] == 0
        assert state["cum_late_closed_funding_usd"] == -2


def test_final_projection_never_reopens_a_stopped_coin_and_checks_all_factors():
    from hl_quant.apps.xsec.factor_limits import factor_limits, record_fill_exposures

    cfg = xsec.XSecAlphaConfig(alt_index_neutralize=True, vol_parity_legs=True)
    meta = {"extra_neutral_loadings": {"alt_index_beta": {"A": 1, "B": 1, "C": 2},
                                        "leg_vol_parity": {"A": .01, "B": .01, "C": .02}}}
    proposed = {"A": 12000, "B": -8000, "C": 0}
    guard = factor_limits(cfg, meta, {}, {"A": 1, "B": 1, "C": 2}, set(proposed))
    assert not guard.check(proposed, 100000)["ok"]
    trimmed = guard.trim(proposed, {}, 100000, 20)
    assert trimmed and trimmed["C"] == 0 and abs(trimmed["B"]) <= 8000
    assert trimmed["A"] > 7900
    assert guard.check(trimmed, 100000)["ok"]
    filled = {"A": {"signed_notional_usd": trimmed["A"]}, "B": {"signed_notional_usd": -4000}}
    state = {}
    record_fill_exposures(state, cfg, meta, filled, 100000)
    assert not state["post_fill_neutrality"]["ok"]
    assert "leg_vol_parity" in state["post_fill_neutrality"]["breaches"]
    assert guard.trim(proposed, {"UNKNOWN": 100}, 100000, 20) is None


def test_nav_guard_does_not_consume_unconfirmed_funding(tmp_path):
    from hl_quant.apps.xsec.valuation import mark_portfolio

    h = 3_600_000
    start = 500000 * h
    state = {"equity_usd": 1000.0, "positions": {}, "pending_funding": {
        "ETH": [{"hour": start // h, "notional": 10000, "estimate": -2, "opened_ms": start-h}]}}
    args = dict(state_dir=tmp_path, state=state, dt_cap_h=24, cfg=xsec.XSecAlphaConfig(), candles={},
                precomputed_betas={}, ctxs={}, fund_hist={"ETH": [{"time": start, "fundingRate": .01}]})
    blocked = mark_portfolio(ts_ms=start+h, prev_ms=start, **args)
    assert blocked.nav_guard_triggered and blocked.tick_funding_pnl == 0
    assert state["pending_funding"]["ETH"]
    confirmed = mark_portfolio(ts_ms=start+2*h, prev_ms=start+h, **args)
    assert confirmed.tick_funding_pnl == -100
    assert not state["pending_funding"]
    assert mark_portfolio(ts_ms=start+3*h, prev_ms=start+2*h, **args).tick_funding_pnl == 0
