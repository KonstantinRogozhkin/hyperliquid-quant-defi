"""Offline unit tests for hl_quant.strategy_sandbox and run_hl_neutral_sandbox CLI."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from hl_quant import alpha_families as af
from hl_quant import strategy_sandbox as ss

HOUR_MS = 3_600_000


def _make_synthetic_bundle(
    *,
    hours: int = 240,
    coins: tuple[str, ...] = ("BTC", "ETH", "SOL", "ARB", "DOGE", "LINK"),
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_ts = 1_700_000_000_000
    hour_grid = [base_ts + i * HOUR_MS for i in range(hours)]

    btc_noise = rng.normal(0.0, 0.004, size=hours)
    rows: list[dict[str, float | int | str]] = []
    for c_idx, coin in enumerate(coins):
        if coin == "BTC":
            rets = btc_noise
        else:
            # Mean-reverting idiosyncratic component + mild BTC beta
            idio = np.zeros(hours, dtype=float)
            for t in range(1, hours):
                idio[t] = -0.35 * idio[t - 1] + rng.normal(0.0, 0.005)
            rets = 0.4 * btc_noise + idio

        hl_px = 100.0 * np.exp(np.cumsum(rets))
        by_px = hl_px * (1.0 + rng.normal(0.0, 0.0005, size=hours))
        hl_rate = rng.normal(0.0001 * (1 if c_idx % 2 == 0 else -1), 0.00005, size=hours)
        by_rate = rng.normal(0.0, 0.00003, size=hours)

        for t, h_ms in enumerate(hour_grid):
            hl_next = float(hl_rate[t + 1]) if t + 1 < hours else 0.0
            by_next = float(by_rate[t + 1]) if t + 1 < hours else 0.0
            rows.append(
                {
                    "hour_ms": h_ms,
                    "coin": coin,
                    "hl_close": float(hl_px[t]),
                    "hl_notional_usd": 5_000_000.0,
                    "hl_rate_h": float(hl_rate[t]),
                    "hl_fund_next": hl_next,
                    "bybit_close": float(by_px[t]),
                    "bybit_notional_usd": 5_000_000.0,
                    "bybit_rate_h": float(by_rate[t]),
                    "bybit_fund_next": by_next,
                }
            )
    return pd.DataFrame(rows)


VALID_NEUTRAL_STRATEGY = """
import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(market, config):
    close = market.hl_close
    # WideMarketView already shifts all observables by 1 bar so row t only sees <= t-1.
    sig = -close.pct_change().fillna(0.0)
    demeaned = sig.sub(sig.mean(axis=1), axis=0)
    abs_sum = demeaned.abs().sum(axis=1).replace(0.0, np.nan)
    w = demeaned.div(abs_sum, axis=0).fillna(0.0) * 0.6
    w = w.clip(-0.20, 0.20)
    return w.sub(w.mean(axis=1), axis=0)
"""


def test_valid_dollar_neutral_strategy_passes_sandbox() -> None:
    market = af.build_wide_market(_make_synthetic_bundle(hours=240))
    report, stress_ret = ss.evaluate_strategy_with_returns(VALID_NEUTRAL_STRATEGY, market)

    assert report.mode == "hl_single_venue"
    assert report.anti_leakage_ok is True
    assert report.anti_leakage_max_diff <= 1e-6
    assert report.neutrality_ok is True
    assert report.neutrality_violations == []
    assert report.base_metrics["hours"] == 240
    assert "sharpe" in report.stressed_metrics
    assert "sharpe" in report.lag1h_stressed_metrics
    assert "sharpe" in report.ex_top1_stressed_metrics
    assert len(stress_ret) == 240


def test_lookahead_strategy_fails_anti_leakage() -> None:
    lookahead_src = """
import numpy as np
import pandas as pd

def generate_weights(market, config):
    # Uses future close via shift(-1)
    fut_ret = (market.hl_close.shift(-1) / market.hl_close - 1.0).fillna(0.0)
    demeaned = fut_ret.sub(fut_ret.mean(axis=1), axis=0)
    abs_sum = demeaned.abs().sum(axis=1).replace(0.0, np.nan)
    return demeaned.div(abs_sum, axis=0).fillna(0.0).clip(-0.20, 0.20)
"""
    market = af.build_wide_market(_make_synthetic_bundle(hours=240))
    report = ss.evaluate_strategy_source(lookahead_src, market, truncation_hours=48)

    assert report.anti_leakage_ok is False
    assert report.anti_leakage_max_diff > 1e-6
    assert report.passed_dev_gates is False
    assert any(r.startswith("anti_leakage_failed") for r in report.gate_reasons)


def test_non_neutral_long_only_fails_neutrality() -> None:
    long_only_src = """
import pandas as pd

def generate_weights(market, config):
    w = pd.DataFrame(0.10, index=market.hours, columns=market.coins)
    return w
"""
    market = af.build_wide_market(_make_synthetic_bundle(hours=120))
    report = ss.evaluate_strategy_source(long_only_src, market)

    assert report.neutrality_ok is False
    assert any(v.startswith("net_exposure_exceeded") for v in report.neutrality_violations)
    assert report.passed_dev_gates is False


def test_over_concentrated_and_excess_gross_fail_neutrality() -> None:
    over_src = """
import pandas as pd

def generate_weights(market, config):
    w = pd.DataFrame(0.0, index=market.hours, columns=market.coins)
    w["BTC"] = 0.60
    w["ETH"] = -0.60
    return w
"""
    market = af.build_wide_market(_make_synthetic_bundle(hours=120))
    report = ss.evaluate_strategy_source(over_src, market)

    assert report.neutrality_ok is False
    assert any(v.startswith("gross_leverage_exceeded") for v in report.neutrality_violations)
    assert any(v.startswith("single_coin_weight_exceeded") for v in report.neutrality_violations)


@pytest.mark.parametrize(
    "bad_source",
    [
        "import os\ndef generate_weights(market, config): return market.hl_close * 0",
        "import httpx\ndef generate_weights(market, config): return market.hl_close * 0",
        "def generate_weights(market, config):\n    open('/etc/passwd')\n    return market.hl_close * 0",
        "def generate_weights(market, config):\n    eval('1+1')\n    return market.hl_close * 0",
        "def generate_weights(market, config):\n    getattr(generate_weights, '__globals__')\n    return market.hl_close * 0",
        "def helper(market): return market.hl_close * 0",
    ],
)
def test_forbidden_ast_constructs_raise_sandbox_error(bad_source: str) -> None:
    with pytest.raises(ss.StrategySandboxError):
        ss.load_strategy_callable(bad_source)


def test_cross_venue_mode_evaluates_cleanly() -> None:
    cross_src = """
import numpy as np
import pandas as pd

STRATEGY_MODE = "cross_venue"

def generate_weights(market, config):
    spread = (market.hl_rate_h - market.bybit_rate_h).shift(1).fillna(0.0)
    w = np.sign(spread) * 0.15
    return w.fillna(0.0)
"""
    market = af.build_wide_market(_make_synthetic_bundle(hours=160))
    report = ss.evaluate_strategy_source(cross_src, market)

    assert report.mode == "cross_venue"
    assert report.anti_leakage_ok is True
    assert report.neutrality_ok is True
    assert report.base_metrics["hours"] == 160


def test_ex_top1_coin_drops_when_pnl_concentrated_in_one_coin() -> None:
    # Construct a bundle where SOL trends steadily upward and all other coins are flat
    hours = 168
    base_ts = 1_700_000_000_000
    coins = ("BTC", "ETH", "SOL", "ARB")
    rows = []
    for coin in coins:
        for t in range(hours):
            px = 100.0 * (1.01**t) if coin == "SOL" else 100.0
            rows.append(
                {
                    "hour_ms": base_ts + t * HOUR_MS,
                    "coin": coin,
                    "hl_close": px,
                    "hl_notional_usd": 5_000_000.0,
                    "hl_rate_h": 0.0,
                    "hl_fund_next": 0.0,
                }
            )
    market = af.build_wide_market(pd.DataFrame(rows))
    sol_only_neutral = """
import pandas as pd

def generate_weights(market, config):
    w = pd.DataFrame(0.0, index=market.hours, columns=market.coins)
    w["SOL"] = 0.20
    w["ARB"] = -0.20
    return w
"""
    report = ss.evaluate_strategy_source(sol_only_neutral, market, truncation_hours=24)

    assert report.stressed_metrics["total_return"] > 0.05
    assert report.ex_top1_stressed_metrics["total_return"] < 0.0


def test_forward_hold_slicing_and_judge_verdicts() -> None:
    bundle = _make_synthetic_bundle(hours=360)
    market = af.build_wide_market(bundle)
    t0_ms = int(market.hours[192])  # last 168h (7 days) as future hold
    t_end_ms = int(market.hours[-1])

    report, stress_ret = ss.evaluate_strategy_with_returns(
        VALID_NEUTRAL_STRATEGY,
        market,
        eval_start_ms=t0_ms,
        eval_end_ms=t_end_ms,
    )
    assert report.stressed_metrics["hours"] == 168

    # Accepted (+) when forward metrics pass thresholds
    passing_report = ss.StrategyEvalReport(
        code_sha256=report.code_sha256,
        mode=report.mode,
        anti_leakage_ok=True,
        anti_leakage_max_diff=0.0,
        neutrality_ok=True,
        neutrality_violations=[],
        base_metrics={"hours": 168, "sharpe": 2.0, "total_return": 0.03, "max_drawdown": -0.01},
        stressed_metrics={"hours": 168, "sharpe": 1.4, "total_return": 0.02, "max_drawdown": -0.015},
        lag1h_stressed_metrics={"hours": 168, "sharpe": 1.1, "total_return": 0.015, "max_drawdown": -0.02},
        ex_top1_stressed_metrics={"hours": 168, "sharpe": 0.9, "total_return": 0.01, "max_drawdown": -0.02},
        btc_corr=0.05,
        eval_start_ms=t0_ms,
        eval_end_ms=t_end_ms,
        passed_dev_gates=True,
    )
    idx = pd.Index([t0_ms + i * HOUR_MS for i in range(168)])
    s_ret = pd.Series(np.sin(np.arange(168) / 3.0) * 0.01, index=idx)
    orth_existing = pd.DataFrame({"existing_alpha": np.cos(np.arange(168) / 3.0) * 0.01}, index=idx)
    valid_prov = ss.ForwardProvenance(
        code_sha256=passing_report.code_sha256,
        data_sha256="a" * 64,
        config_sha256="b" * 64,
        submitted_at_ms=t0_ms - HOUR_MS,
    )
    verdict_ok = ss.judge_forward_hold(
        passing_report,
        stressed_returns=s_ret,
        existing_returns=orth_existing,
        provenance=valid_prov,
    )
    assert verdict_ok.passed is True
    assert verdict_ok.status == "accepted"
    assert verdict_ok.reasons == []
    assert verdict_ok.metrics["provenance_verified"] is True
    assert verdict_ok.metrics["portfolio_corr_measured"] is True

    # Fail-closed when provenance or existing_returns are omitted by default
    missing_verdict = ss.judge_forward_hold(passing_report)
    assert missing_verdict.passed is False
    assert "forward_provenance_missing" in missing_verdict.reasons
    assert "forward_portfolio_corr_unmeasured" in missing_verdict.reasons

    # Rejected (-) cases
    neg_report = ss.StrategyEvalReport(
        **{**passing_report.to_dict(), "stressed_metrics": {"hours": 168, "sharpe": -0.4, "total_return": -0.02, "max_drawdown": -0.03}}
    )
    assert "forward_negative_stressed" in ss.judge_forward_hold(
        neg_report, stressed_returns=s_ret, existing_returns=orth_existing, provenance=valid_prov
    ).reasons

    beta_report = ss.StrategyEvalReport(**{**passing_report.to_dict(), "btc_corr": 0.35})
    assert "forward_beta_drift" in ss.judge_forward_hold(
        beta_report, stressed_returns=s_ret, existing_returns=orth_existing, provenance=valid_prov
    ).reasons

    dd_report = ss.StrategyEvalReport(
        **{**passing_report.to_dict(), "stressed_metrics": {"hours": 168, "sharpe": 0.8, "total_return": 0.01, "max_drawdown": -0.12}}
    )
    assert "forward_dd_breach" in ss.judge_forward_hold(
        dd_report, stressed_returns=s_ret, existing_returns=orth_existing, provenance=valid_prov
    ).reasons

    short_report = ss.StrategyEvalReport(
        **{**passing_report.to_dict(), "stressed_metrics": {"hours": 48, "sharpe": 1.5, "total_return": 0.01, "max_drawdown": -0.01}}
    )
    assert "forward_too_short" in ss.judge_forward_hold(
        short_report, stressed_returns=s_ret, existing_returns=orth_existing, provenance=valid_prov
    ).reasons

    # High portfolio correlation rejection
    existing = pd.DataFrame({"existing_alpha": s_ret * 2.0}, index=idx)
    corr_verdict = ss.judge_forward_hold(
        passing_report, stressed_returns=s_ret, existing_returns=existing, provenance=valid_prov
    )
    assert corr_verdict.passed is False
    assert "forward_high_portfolio_corr" in corr_verdict.reasons


def test_cli_evaluate_smoke(tmp_path: Path) -> None:
    bundle_path = tmp_path / "dataset_bundle.parquet"
    strategy_path = tmp_path / "strategy.py"
    out_path = tmp_path / "result.json"

    _make_synthetic_bundle(hours=200).to_parquet(bundle_path, index=False)
    strategy_path.write_text(VALID_NEUTRAL_STRATEGY, encoding="utf-8")

    script = Path(__file__).resolve().parents[1] / "scripts" / "analytics" / "run_hl_neutral_sandbox.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "evaluate",
            "--bundle",
            str(bundle_path),
            "--strategy",
            str(strategy_path),
            "--forward-judge",
            "--output",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert len(data["data_sha256"]) == 64
    assert data["report"]["anti_leakage_ok"] is True
    assert data["report"]["neutrality_ok"] is True
    assert data["forward_verdict"]["status"] in {"accepted", "rejected"}
    assert out_path.exists()


def test_wide_market_view_shifts_observables_causally() -> None:
    market = af.build_wide_market(_make_synthetic_bundle(hours=40))
    view = ss.WideMarketView(market)
    assert view.hl_close.iloc[0].isna().all()
    pd.testing.assert_frame_equal(view.hl_close.iloc[1:], market.hl_close.iloc[:-1].set_axis(view.hl_close.index[1:]))


def test_cross_venue_rejects_hl_only_bundle() -> None:
    bundle = _make_synthetic_bundle(hours=60).drop(columns=["bybit_close", "bybit_notional_usd", "bybit_rate_h", "bybit_fund_next"])
    market = af.build_wide_market(bundle)
    cross_src = """
STRATEGY_MODE = "cross_venue"
def generate_weights(market, config):
    return market.hl_close * 0.0 + 0.1
"""
    with pytest.raises(ss.StrategySandboxError, match="hedge venue data"):
        ss.evaluate_strategy_source(cross_src, market)


def test_ex_top1_ranks_by_stressed_net_pnl() -> None:
    hours = 120
    base_ts = 1_700_000_000_000
    coins = ("BTC", "ETH", "SOL", "ARB")
    rows = []
    for coin in coins:
        for t in range(hours):
            if coin == "SOL":
                # Steady upward drift with zero turnover -> positive net PnL
                px = 100.0 * (1.003**t)
            elif coin == "ETH":
                # Mild drift, high turnover will make net PnL negative under 5 bps stress
                px = 100.0 * (1.0005**t)
            else:
                px = 100.0
            rows.append(
                {
                    "hour_ms": base_ts + t * HOUR_MS,
                    "coin": coin,
                    "hl_close": px,
                    "hl_notional_usd": 5_000_000.0,
                    "hl_rate_h": 0.0,
                    "hl_fund_next": 0.0,
                }
            )
    market = af.build_wide_market(pd.DataFrame(rows))
    strat = """
import pandas as pd

def generate_weights(market, config):
    w = pd.DataFrame(0.0, index=market.hours, columns=market.coins)
    # SOL held steadily (+0.20)
    w["SOL"] = 0.20
    # ETH flips +/-0.20 every hour -> high gross turnover cost, negative net PnL
    flip = pd.Series([0.20 if i % 2 == 0 else -0.20 for i in range(len(market.hours))], index=market.hours)
    w["ETH"] = flip
    w["ARB"] = -(w["SOL"] + w["ETH"])
    return w
"""
    report = ss.evaluate_strategy_source(strat, market, truncation_hours=24)
    # Removing SOL (the actual net profit contributor) must drop total_return below stressed_metrics
    assert report.ex_top1_stressed_metrics["total_return"] < report.stressed_metrics["total_return"]


def test_missing_btc_benchmark_fails_gates_and_forward_judge() -> None:
    bundle = _make_synthetic_bundle(hours=200, coins=("ETH", "SOL", "ARB", "DOGE"))
    market = af.build_wide_market(bundle)
    report = ss.evaluate_strategy_source(VALID_NEUTRAL_STRATEGY, market)

    assert report.btc_corr is None
    assert report.passed_dev_gates is False
    assert "btc_benchmark_unavailable" in report.gate_reasons

    verdict = ss.judge_forward_hold(report)
    assert verdict.passed is False
    assert "forward_btc_benchmark_unavailable" in verdict.reasons


def test_cli_parse_coins_preserves_kilo_prefix() -> None:
    import importlib.util

    script = Path(__file__).resolve().parents[1] / "scripts" / "analytics" / "run_hl_neutral_sandbox.py"
    spec = importlib.util.spec_from_file_location("run_hl_neutral_sandbox", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod._parse_coins("btc, kPEPE, KSHIB, eth") == ["BTC", "kPEPE", "kSHIB", "ETH"]


def test_grouped_day_lookahead_fails_multi_cutoff_causality() -> None:
    grouped_lookahead_src = """
import pandas as pd

def generate_weights(market, config):
    # Groups by UTC day and broadcasts each day's last observed close to earlier hours of that day
    day_last = market.hl_close.groupby(market.hours // 86_400_000).transform("last")
    sig = (day_last / market.hl_close - 1.0).fillna(0.0)
    demeaned = sig.sub(sig.mean(axis=1), axis=0)
    abs_sum = demeaned.abs().sum(axis=1).replace(0.0, 1.0)
    return (demeaned.div(abs_sum, axis=0) * 0.6).clip(-0.20, 0.20)
"""
    market = af.build_wide_market(_make_synthetic_bundle(hours=240))
    report = ss.evaluate_strategy_source(grouped_lookahead_src, market, truncation_hours=48)
    assert report.anti_leakage_ok is False
    assert any(r.startswith("anti_leakage_failed") for r in report.gate_reasons)


def test_cex_funding_separates_hourly_signal_from_discrete_settlements() -> None:
    import importlib.util

    script = Path(__file__).resolve().parents[1] / "scripts" / "analytics" / "run_hl_neutral_sandbox.py"
    spec = importlib.util.spec_from_file_location("run_hl_neutral_sandbox", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    hours = [i * HOUR_MS for i in range(16)]
    k_df = pd.DataFrame({"hour_ms": hours, "bybit_close": [100.0] * 16, "bybit_notional_usd": [1e6] * 16})
    f_df = pd.DataFrame({"time_ms": [0, 8 * HOUR_MS], "funding_rate": [0.0008, 0.0016]})
    out = mod._compute_cex_funding_columns(k_df, f_df, "bybit")

    # Hourly-equivalent signal is rate / 8.0 and forward-filled across the 8h interval
    assert out.loc[0, "bybit_rate_h"] == pytest.approx(0.0001)
    assert out.loc[5, "bybit_rate_h"] == pytest.approx(0.0001)
    assert out.loc[8, "bybit_rate_h"] == pytest.approx(0.0002)
    # Discrete settlement cash flow lands only on the settlement boundary (hour 7 -> next bar 8)
    assert out.loc[0, "bybit_fund_next"] == pytest.approx(0.0)
    assert out.loc[7, "bybit_fund_next"] == pytest.approx(0.0016)


def test_deep_quality_gates_reject_micro_gross_and_compute_oou() -> None:
    micro_gross_src = """
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(market, config):
    r = market.hl_close.pct_change().fillna(0.0)
    sig = -r.sub(r.mean(axis=1), axis=0)
    abs_sum = sig.abs().sum(axis=1).replace(0.0, 1.0)
    return (sig.div(abs_sum, axis=0) * 0.01).fillna(0.0)
"""
    dev_market = af.build_wide_market(_make_synthetic_bundle(hours=400))
    oou_df = _make_synthetic_bundle(hours=200)
    oou_df["coin"] = oou_df["coin"].map({"BTC": "XRP", "ETH": "BNB", "SOL": "ADA", "ARB": "LTC"}).fillna(oou_df["coin"])
    oou_market = af.build_wide_market(oou_df)

    report, _, _ = ss.evaluate_strategy_full(
        micro_gross_src,
        dev_market,
        truncation_hours=48,
        deep_gates=ss.DeepQualityGates(),
        oou_market=oou_market,
    )
    assert report.passed_dev_gates is False
    assert any(r.startswith("mean_gross_low:") for r in report.gate_reasons)
    assert any(r.startswith("active_hours_low:") for r in report.gate_reasons)
    assert any(r.startswith("oou_mean_gross_low:") for r in report.gate_reasons)
    assert report.deep_metrics["oou_n_coins"] == len(oou_market.coins)
    assert "loco_min_sharpe" in report.deep_metrics
    assert "h1_sharpe" in report.deep_metrics and "h2_sharpe" in report.deep_metrics
    assert "stress10bp_sharpe" in report.deep_metrics and "lag2h_sharpe" in report.deep_metrics


def test_eight_feature_wide_market_view_and_anti_leakage_parity() -> None:
    df = _make_synthetic_bundle(hours=200)
    df["hl_open"] = df["hl_close"] * 0.998
    df["hl_high"] = df["hl_close"] * 1.006
    df["hl_low"] = df["hl_close"] * 0.992
    df["hl_trades"] = 1200.0 + (df["hour_ms"] // HOUR_MS) % 50
    df["hl_premium"] = df["hl_rate_h"] * 1.4

    market = af.build_wide_market(df)
    view = ss.WideMarketView(market)
    assert view.hl_open.iloc[0].isna().all()
    assert view.hl_high.iloc[0].isna().all()
    assert view.hl_low.iloc[0].isna().all()
    assert view.hl_trades.iloc[0].isna().all()
    assert view.hl_premium.iloc[0].isna().all()
    assert view.hl_open.iloc[1].equals(market.hl_open.iloc[0])
    assert view.hl_premium.iloc[1].equals(market.hl_premium.iloc[0])

    eight_feat_src = """
import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(market, config):
    rng = (market.hl_high - market.hl_low).replace(0.0, np.nan)
    clv = ((market.hl_close - market.hl_low) / rng).fillna(0.5)
    avg_trade = (market.hl_notional / market.hl_trades.replace(0.0, np.nan)).fillna(0.0)
    basis_wedge = (market.hl_premium - market.hl_rate_h).fillna(0.0)
    body = ((market.hl_close - market.hl_open) / market.hl_open.replace(0.0, np.nan)).fillna(0.0)
    sig = -(clv - 0.5) - basis_wedge * 50.0 + np.log1p(avg_trade.clip(lower=0.0)) * 0.01 - body
    demeaned = sig.sub(sig.mean(axis=1), axis=0)
    abs_sum = demeaned.abs().sum(axis=1).replace(0.0, np.nan)
    w = (demeaned.div(abs_sum, axis=0).fillna(0.0) * 0.80).clip(-0.20, 0.20)
    return w.sub(w.mean(axis=1), axis=0)
"""
    report, _ = ss.evaluate_strategy_with_returns(eight_feat_src, market, truncation_hours=48)
    assert report.anti_leakage_ok is True
    assert report.neutrality_ok is True
    assert ss.DeepQualityGates().min_h2_sharpe == pytest.approx(0.50)

    # Lookahead via hl_premium.shift(-1) must fail anti-leakage on 8-feature view
    premium_leak_src = """
import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(market, config):
    sig = market.hl_premium.shift(-1).fillna(0.0)
    demeaned = sig.sub(sig.mean(axis=1), axis=0)
    abs_sum = demeaned.abs().sum(axis=1).replace(0.0, np.nan)
    return (demeaned.div(abs_sum, axis=0).fillna(0.0) * 0.60).clip(-0.20, 0.20)
"""
    leak_report = ss.evaluate_strategy_source(premium_leak_src, market, truncation_hours=48)
    assert leak_report.anti_leakage_ok is False


def test_sandbox_has_zero_pickle_and_legacy_3feat_fallback() -> None:
    sandbox_src = Path(ss.__file__).read_text(encoding="utf-8")
    assert "import pickle" not in sandbox_src
    assert "pickle.loads" not in sandbox_src

    legacy_market = af.build_wide_market(_make_synthetic_bundle(hours=96))
    view = ss.WideMarketView(legacy_market)
    assert view.hl_open.iloc[1:].equals(view.hl_close.iloc[1:])
    assert float(view.hl_trades.iloc[1:].abs().max().max()) == 0.0
    assert float(view.hl_premium.iloc[1:].abs().max().max()) == 0.0


def test_eval_slice_flat_strategy_fails_slice_neutrality_and_min_forward_hours_cli(tmp_path: Path) -> None:
    bundle = _make_synthetic_bundle(hours=240)
    market = af.build_wide_market(bundle)
    cutoff_ms = int(market.hours[192])  # last 48h slice

    # Active in first 192h (dev), completely flat (0.0) in the last 48h (OOS slice)
    flat_in_oos_src = f"""
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(market, config):
    r = -market.hl_close.pct_change().fillna(0.0)
    d = r.sub(r.mean(axis=1), axis=0)
    s = d.abs().sum(axis=1).replace(0.0, 1.0)
    w = (d.div(s, axis=0) * 0.6).clip(-0.20, 0.20)
    w = w.sub(w.mean(axis=1), axis=0)
    w.loc[w.index >= {cutoff_ms}] = 0.0
    return w
"""
    report, _, _ = ss.evaluate_strategy_full(
        flat_in_oos_src,
        market,
        eval_start_ms=cutoff_ms,
        eval_end_ms=int(market.hours[-1]),
        truncation_hours=24,
    )
    assert report.neutrality_ok is False
    assert "eval_slice_zero_active_hours" in report.neutrality_violations

    # CLI --min-forward-hours enforces 14d (288h) requirement on a 168h window while accepting valid provenance + corr
    bundle_path = tmp_path / "b.parquet"
    strat_path = tmp_path / "s.py"
    existing_path = tmp_path / "existing.parquet"
    bundle_long = _make_synthetic_bundle(hours=400)
    bundle_long.to_parquet(bundle_path, index=False)
    strat_path.write_text(VALID_NEUTRAL_STRATEGY, encoding="utf-8")

    m_long = af.build_wide_market(bundle_long)
    t_start = int(m_long.hours[200])
    t_end = int(m_long.hours[367])  # 168 hours
    rng = np.random.default_rng(7)
    pd.DataFrame({"pool_ens": rng.normal(0.0, 0.004, size=len(m_long.hours))}, index=pd.Index(m_long.hours, name="hour_ms")).to_parquet(
        existing_path
    )

    script = Path(__file__).resolve().parents[1] / "scripts" / "analytics" / "run_hl_neutral_sandbox.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "evaluate",
            "--bundle",
            str(bundle_path),
            "--strategy",
            str(strat_path),
            "--eval-start-ms",
            str(t_start),
            "--eval-end-ms",
            str(t_end),
            "--submitted-at-ms",
            str(t_start),
            "--existing-returns",
            str(existing_path),
            "--forward-judge",
            "--min-forward-hours",
            "288",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    fv = data["forward_verdict"]
    assert fv["metrics"]["provenance_verified"] is True
    assert fv["metrics"]["portfolio_corr_measured"] is True
    assert "forward_too_short" in fv["reasons"]
    assert "forward_provenance_missing" not in fv["reasons"]
    assert "forward_portfolio_corr_unmeasured" not in fv["reasons"]


def test_deep_gates_trim_leading_warmup_before_stability_splits() -> None:
    df = _make_synthetic_bundle(hours=1080, seed=11)
    market = af.build_wide_market(df)
    warmup_code = """
import pandas as pd

def generate_weights(view, config):
    w = pd.DataFrame(0.0, index=view.hl_close.index, columns=view.hl_close.columns)
    k = int(config.get("warmup", 360))
    if len(w) > k:
        w.iloc[k:, 0] = 0.25
        w.iloc[k:, 1] = -0.25
    return w
"""
    rep = ss.evaluate_strategy_source(
        warmup_code,
        market,
        config={"warmup": 360},
        mode="hl_single_venue",
    )
    dm = rep.deep_metrics
    assert dm["active_hours_frac"] == pytest.approx(720 / 1080, abs=0.01)

    sim = ss._simulate_mode(
        market,
        ss._normalize_weights(
            ss._run_strategy_subprocess(warmup_code, market, {"warmup": 360})[0],
            market,
            active_mode="hl_single_venue",
            enforce_liquid_mask=True,
        ),
        mode="hl_single_venue",
        one_way_cost_bps=5.0,
    )
    ret_stab = sim["ret"].to_numpy(dtype=float)[360:]
    b1, b2 = len(ret_stab) // 3, (2 * len(ret_stab)) // 3
    assert dm["m1_sharpe"] == pytest.approx(round(ss._series_sharpe(ret_stab[:b1]), 4), abs=1e-4)
    assert dm["m2_sharpe"] == pytest.approx(round(ss._series_sharpe(ret_stab[b1:b2]), 4), abs=1e-4)
    assert dm["m3_sharpe"] == pytest.approx(round(ss._series_sharpe(ret_stab[b2:]), 4), abs=1e-4)
    assert dm["h1_sharpe"] == pytest.approx(round(ss._series_sharpe(ret_stab[: len(ret_stab) // 2]), 4), abs=1e-4)

    # Leading silence > 50% of the window MUST NOT be trimmed (prevents sleeping to game stability).
    rep_late = ss.evaluate_strategy_source(
        warmup_code,
        market,
        config={"warmup": 720},
        mode="hl_single_venue",
    )
    assert rep_late.deep_metrics["active_hours_frac"] == pytest.approx(360 / 1080, abs=0.01)
    assert rep_late.deep_metrics["m1_sharpe"] == 0.0



