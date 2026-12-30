"""Unit & integration tests for FinzData feed, macro filter, Yahoo fallback, scheduler job & creator MCP client."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from hl_quant.alpha.forward_paper.market_feeds import fetch_yf_daily_cached
from hl_quant.apps.finzdata_creator import (
    PUBLIC_CREATOR_STRATEGIES,
    assert_ip_safe_strategy,
    build_dated_spec,
    format_creator_application_email,
    parse_mcp_tool_payload,
    record_json_entry,
    summarize_backtest_result,
)
from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.portfolios.runner import run_portfolio_ticks
from hl_quant.autopilot.portfolios.spec import PortfolioConfigError, load_portfolio_specs
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.redaction import redact_secrets
from hl_quant.data.finzdata_feed import (
    DEFAULT_FUTURES_ROOTS,
    FinzDataApiError,
    build_finzdata_feed_view,
    fetch_finzdata_daily_bars_for_yf_tickers,
    is_high_short_interest_symbol,
    run_finzdata_feed_sync,
)
from hl_quant.common.job_schedule import JOB_SCHEDULE_BY_NAME
from hl_quant.portfolio.finzdata_macro_filter import (
    MAX_FINZDATA_MACRO_AGE_DAYS,
    evaluate_finzdata_macro_scale,
    read_latest_finzdata_macro,
)
from hl_quant.scheduler import build_job_specs
from hl_quant.scheduling.common import _redact_worker_error
from hl_quant.scheduling.specs import _apply_optional_v2_scheduler_jobs

NOW = datetime(2026, 12, 30, 21, 50, tzinfo=timezone.utc)
NOW_MS = int(NOW.timestamp() * 1000)
DAY_MS = 86_400_000


def test_finzdata_secret_redaction() -> None:
    raw = "Error with FINZDATA_API_KEY=fz_supersecretvalue123456 and bare fz_anothersecret987654"
    red = redact_secrets(raw)
    assert "fz_supersecretvalue123456" not in red
    assert "fz_anothersecret987654" not in red
    assert "[REDACTED]" in red
    wred = _redact_worker_error(raw)
    assert "fz_supersecretvalue123456" not in wred
    assert "fz_anothersecret987654" not in wred


def test_finzdata_feed_skips_cleanly_without_key(tmp_path: Path) -> None:
    res = run_finzdata_feed_sync(tmp_path, now_utc=NOW, environ={})
    assert res["status"] == "skipped_no_key"
    assert not (tmp_path / "hl_finzdata_feed" / "snapshot.json").exists()


def _mock_finzdata_fetcher(version: int = 1):
    def _fetch(path: str, params: dict[str, Any]) -> Any:
        if path == "/v1/model/latest":
            return {
                "as_of_date": "2026-12-30",
                "labels": {
                    "macro_quadrant": {"label": "STAGFLATION" if version == 1 else "REFLATION"},
                    "growth_level": {"label": "BELOW_TREND"},
                    "inflation_direction": {"label": "RISING"},
                    "market_stress": {"label": "STRESSED", "probability": 0.9932},
                    "fincond_direction": {"label": "FLAT"},
                    "credit_direction": {"label": "FLAT"},
                    "liquidity_direction": {"label": "FLAT"},
                    "credit_stress": {"label": "BENIGN"},
                },
                "nowcast": {"macro_quadrant": "REFLATION"},
            }
        if path == "/v1/crypto/flows":
            return {
                "rows": [
                    {
                        "date": "2026-12-29",
                        "btc_etf_7d_usd_m": 449.3 * version,
                        "eth_etf_7d_usd_m": 19.7,
                        "stablecoin_supply_bn": 278.74,
                        "stablecoin_7d_chg_bn": -0.15,
                    }
                ]
            }
        if path == "/v1/index/bars":
            sym = params["symbol"]
            return {"columns": ["symbol", "date", "open", "high", "low", "close"], "rows": [[sym, "2026-12-29", 15.5, 16.0, 15.4, 15.55]]}
        if path == "/v1/gex/daily":
            tk = params["ticker"]
            return {"rows": [{"date": "2026-12-29", "ticker": tk, "net_gex_bn": -94.0 if tk == "SPX" else 1.2, "flip": 7600.0}]}
        if path == "/v1/short_interest":
            tk = params["ticker"]
            return {"rows": [{"date": "2026-12-29", "ticker": tk, "short_pct_float": 18.5 if tk == "MSTR" else 3.2}]}
        if path == "/v1/cot":
            return {"rows": [{"date": "2026-12-22", "market": params["market"], "net": 12345}]}
        if path == "/v1/futures/bars":
            return {"rows": [{"date": "2026-12-29", "root": params["root"], "close": 5900.0}]}
        if path == "/v1/macro":
            return {"rows": [{"date": "2026-12-25", "series": params["series"], "value": 1.0}]}
        raise AssertionError(f"Unexpected path {path}")

    return _fetch


def test_finzdata_feed_full_sync_and_immutable_vintage(tmp_path: Path) -> None:
    snap1 = run_finzdata_feed_sync(
        tmp_path,
        now_utc=NOW,
        max_tickers=10,
        endpoint_fetcher=_mock_finzdata_fetcher(version=1),
        environ={"FINZDATA_API_KEY": "fz_test_key_1234567890"},
    )
    assert snap1["status"] == "ok"
    assert snap1["errors_count"] == 0
    assert snap1["vintage_files_written"] == 8
    assert snap1["macro_model"]["macro_quadrant"] == "STAGFLATION"
    assert snap1["macro_model"]["risk_off_count"] == 3
    assert snap1["macro_model"]["market_stress_prob"] == pytest.approx(0.9932)
    assert snap1["gex_summary"]["spx_net_gex_bn"] == pytest.approx(-94.0)
    assert "MSTR" in snap1["short_interest_summary"]["high_si_tickers"]
    assert snap1["index_latest"]["VIX"] == pytest.approx(15.55)

    v_model = tmp_path / "hl_finzdata_feed" / "vintage" / "model_latest" / "2026-12-30.json"
    orig_bytes = v_model.read_bytes()
    manifest_before = read_json_safe(tmp_path / "hl_finzdata_feed" / "vintage" / "manifest.json")
    assert isinstance(manifest_before, dict)
    assert "model_latest/2026-12-30.json" in manifest_before["files"]

    # Second same-day sync updates live files but MUST NOT overwrite immutable vintage files.
    snap2 = run_finzdata_feed_sync(
        tmp_path,
        now_utc=NOW,
        max_tickers=10,
        endpoint_fetcher=_mock_finzdata_fetcher(version=2),
        environ={"FINZDATA_API_KEY": "fz_test_key_1234567890"},
    )
    assert snap2["vintage_files_written"] == 0
    assert snap2["macro_model"]["macro_quadrant"] == "REFLATION"
    assert v_model.read_bytes() == orig_bytes

    view = build_finzdata_feed_view(tmp_path, now_utc=NOW + timedelta(hours=2))
    assert view["status"] == "ok"
    assert view["age_hours"] == pytest.approx(2.0)


def test_finzdata_feed_handles_plan_restricted_and_rate_limit(tmp_path: Path) -> None:
    def _partial_fetch(path: str, params: dict[str, Any]) -> Any:
        if path == "/v1/gex/daily":
            raise FinzDataApiError("HTTP 403 on /v1/gex/daily", status_code=403, kind="plan_restricted")
        if path == "/v1/short_interest":
            raise FinzDataApiError("HTTP 429 on /v1/short_interest", status_code=429, kind="rate_limited")
        return _mock_finzdata_fetcher(version=1)(path, params)

    snap = run_finzdata_feed_sync(
        tmp_path,
        now_utc=NOW,
        max_tickers=10,
        endpoint_fetcher=_partial_fetch,
        environ={"FINZDATA_API_KEY": "fz_test_key_1234567890"},
    )
    assert snap["status"] == "partial"
    assert snap["datasets_status"]["gex_daily"]["status"] == "plan_restricted"
    assert snap["datasets_status"]["short_interest"]["status"] == "rate_limited"
    assert snap["datasets_status"]["model_latest"]["status"] == "ok"


def test_finzdata_macro_filter_logic_and_freshness(tmp_path: Path) -> None:
    assert evaluate_finzdata_macro_scale(macro_snapshot=None)["reason"] == "missing_finzdata_macro"
    assert evaluate_finzdata_macro_scale(macro_snapshot={"macro_quadrant": "CALM"})["scale"] == 1.0

    calm = evaluate_finzdata_macro_scale(
        macro_snapshot={"market_stress_prob": 0.20, "risk_off_count": 1, "macro_quadrant": "GOLDILOCKS"}
    )
    assert calm["triggered"] is False
    assert calm["scale"] == 1.0

    by_prob = evaluate_finzdata_macro_scale(
        macro_snapshot={"market_stress_prob": 0.9932, "risk_off_count": 3, "macro_quadrant": "STAGFLATION"}
    )
    assert by_prob["triggered"] is True
    assert by_prob["scale"] == pytest.approx(0.65)

    by_score = evaluate_finzdata_macro_scale(
        macro_snapshot={"market_stress_prob": 0.10, "risk_off_count": 5, "macro_quadrant": "SLOWDOWN"}
    )
    assert by_score["triggered"] is True
    assert by_score["scale"] == pytest.approx(0.65)

    fresh_day = (NOW - timedelta(days=MAX_FINZDATA_MACRO_AGE_DAYS)).strftime("%Y-%m-%d")
    stale_day = (NOW - timedelta(days=MAX_FINZDATA_MACRO_AGE_DAYS + 1)).strftime("%Y-%m-%d")
    snap_path = tmp_path / "hl_finzdata_feed" / "snapshot.json"
    write_json_atomic(snap_path, {"as_of_date": fresh_day, "macro_model": {"as_of_date": fresh_day, "risk_off_count": 4}})
    assert read_latest_finzdata_macro(tmp_path, now_ms=NOW_MS) is not None
    write_json_atomic(snap_path, {"as_of_date": stale_day, "macro_model": {"as_of_date": stale_day, "risk_off_count": 4}})
    assert read_latest_finzdata_macro(tmp_path, now_ms=NOW_MS) is None


def test_lab_v5_finzdata_macro_portfolio_ticks_and_validation(tmp_path: Path) -> None:
    specs = {s.id: s for s in load_portfolio_specs(Path("config"))}
    assert "lab_v5_finzdata_macro" in specs
    day_str = (NOW - timedelta(days=1)).strftime("%Y-%m-%d")
    write_json_atomic(
        tmp_path / "hl_finzdata_feed" / "snapshot.json",
        {
            "as_of_date": day_str,
            "macro_model": {
                "as_of_date": day_str,
                "macro_quadrant": "STAGFLATION",
                "market_stress_prob": 0.95,
                "risk_off_count": 3,
            },
        },
    )
    market = {
        "closes": {"BTC": [100.0 + i for i in range(75)], "ETH": [50.0 - i / 10 for i in range(75)]},
        "mids": {"BTC": 175.0, "ETH": 42.0},
        "funding": {"BTC": 10.0, "ETH": -5.0},
    }
    out = run_portfolio_ticks(tmp_path, AutopilotConfig(), market, [specs["lab_v5_finzdata_macro"]], now_ms=NOW_MS)
    assert out["lab_v5_finzdata_macro"]["status"] == "ok"
    state = read_json_safe(tmp_path / "hl_portfolios/lab_v5_finzdata_macro/state.json")
    assert isinstance(state, dict)
    seen = state["risk_telemetry"]["evidence_allocation"]["finzdata_macro_filter"]
    assert seen["triggered"] is True
    assert seen["scale"] == pytest.approx(0.65)
    assert seen["reason"] == "macro_stress_derisk"

    bad = tmp_path / "bad_cfg"
    (bad / "portfolios").mkdir(parents=True)
    (bad / "portfolios" / "bad.yaml").write_text(
        """
id: bad_fz
name: Bad FZ
runner: virtual
allocator:
  type: vol_target_sharpe
  params:
    enable_finzdata_macro_filter: true
    finzdata_risk_off_threshold: 9
    prior_weights:
      xs_funding_shock_paper: 0.1
""",
        encoding="utf-8",
    )
    with pytest.raises(PortfolioConfigError, match="finzdata_risk_off_threshold"):
        load_portfolio_specs(bad)


def test_finzdata_daily_bars_mapper_and_market_feeds_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _mock_fetch(path: str, params: dict[str, Any]) -> Any:
        if path == "/v1/index/bars" and params["symbol"] == "VIX":
            return {"columns": ["symbol", "date", "open", "high", "low", "close"], "rows": [["VIX", "2026-12-29", 15.5, 16.0, 15.4, 15.55]]}
        if path == "/v1/prices/daily" and params["symbol"] == "SPY":
            return {"rows": [{"date": "2026-12-29", "open": 590.0, "high": 595.0, "low": 589.0, "close": 594.0, "volume": 1000000}]}
        return {"rows": []}

    df = fetch_finzdata_daily_bars_for_yf_tickers(
        ["^VIX", "SPY", "EURUSD=X"],
        start_date="2026-12-01",
        end_date="2026-12-30",
        api_key="fz_test_key_1234567890",
        endpoint_fetcher=_mock_fetch,
    )
    assert set(df["ticker"]) == {"^VIX", "SPY"}
    assert "EURUSD=X" not in set(df["ticker"])

    # Verify fetch_yf_daily_cached routes mapped tickers to FinzData and falls back to Yahoo for the rest.
    yahoo_called: list[str] = []

    def _fake_fz_bars(tickers, **_kw):
        return pd.DataFrame(
            [
                {
                    "day": pd.Timestamp("2026-12-29", tz="UTC"),
                    "ticker": "SPY",
                    "open": 590.0,
                    "high": 595.0,
                    "low": 589.0,
                    "close": 594.0,
                    "volume": 100.0,
                }
            ]
        )

    def _fake_yf_consistent(_client, ticker, **_kw):
        yahoo_called.append(ticker)
        return (
            [
                {
                    "day": pd.Timestamp("2026-12-29", tz="UTC"),
                    "ticker": ticker,
                    "open": 1.1,
                    "high": 1.12,
                    "low": 1.09,
                    "close": 1.11,
                    "volume": 10.0,
                }
            ],
            False,
        )

    monkeypatch.setenv("HL_FINZDATA_PRIMARY_MARKET_FEED", "true")
    monkeypatch.setenv("FINZDATA_API_KEY", "fz_test_key_1234567890")
    monkeypatch.setattr("hl_quant.alpha.forward_paper.market_feeds.fetch_finzdata_daily_bars_for_yf_tickers", _fake_fz_bars)
    monkeypatch.setattr("hl_quant.alpha.forward_paper.market_feeds._fetch_yf_consistent", _fake_yf_consistent)

    combined, _marks, health = fetch_yf_daily_cached(tmp_path, ["SPY", "EURUSD=X"], now_utc=NOW)
    assert "SPY" not in yahoo_called
    assert "EURUSD=X" in yahoo_called
    assert health.get("finzdata_tickers") == 1
    assert set(combined["ticker"]) == {"SPY", "EURUSD=X"}


def test_finzdata_creator_catalog_ip_safety_and_mcp_parsing() -> None:
    for strat in PUBLIC_CREATOR_STRATEGIES:
        assert_ip_safe_strategy(strat)
        dated = build_dated_spec(strat, days=175, now_utc=NOW)
        assert dated["start"] < dated["end"]

    rpc = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "content": [
                {"type": "text", "text": "FinzData access: AI preview notice"},
                {"type": "text", "text": '{"ok": true, "result": {"valid": true, "stats": {"sharpe": 0.91, "cagr": 0.14}}}'},
            ]
        },
    }
    parsed = parse_mcp_tool_payload(rpc)
    assert parsed["ok"] is True
    summary = summarize_backtest_result(PUBLIC_CREATOR_STRATEGIES[0], parsed)
    assert summary["sharpe"] == pytest.approx(0.91)
    assert summary["annual_return"] == pytest.approx(0.14)

    body = format_creator_application_email(
        handle="@hlquant",
        site_url="https://hl.rogozhkin.com/",
        approach="Point-in-time DSR-gated research.",
        name="Konstantin",
    )
    assert "@hlquant" in body and "https://hl.rogozhkin.com/" in body


def test_finzdata_creator_preserves_zero_metrics_and_list_records(tmp_path: Path) -> None:
    payload = {
        "ok": True,
        "result": {
            "valid": True,
            "stats": {"cagr": 0.0, "return": 0.5, "sharpe": 0.0, "max_drawdown": 0.0, "max_dd": -0.2},
            "overfitting": {"deflated_sharpe": 0.0},
        },
    }
    summary = summarize_backtest_result(PUBLIC_CREATOR_STRATEGIES[0], payload)
    assert summary["annual_return"] == 0.0
    assert summary["sharpe"] == 0.0
    assert summary["dsr"] == 0.0
    assert summary["max_dd"] == 0.0

    rec_path = tmp_path / "published_strategies.json"
    record_json_entry(rec_path, {"strategy_id": "s1", "slug": "one"}, key_field="strategy_id")
    items = record_json_entry(rec_path, {"strategy_id": "s2", "slug": "two"}, key_field="strategy_id")
    assert [i["strategy_id"] for i in items] == ["s1", "s2"]
    updated = record_json_entry(rec_path, {"strategy_id": "s1", "slug": "one-v2"}, key_field="strategy_id")
    assert len(updated) == 2
    assert {i["strategy_id"]: i["slug"] for i in updated} == {"s1": "one-v2", "s2": "two"}


def test_finzdata_market_feed_rejects_stale_truncation_and_respects_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Existing healthy 2-bar cache must not be replaced by a 1-bar truncated FinzData response.
    cache_path = tmp_path / "yf_daily_cache.parquet"
    pd.DataFrame(
        [
            {"day": pd.Timestamp("2026-12-28", tz="UTC"), "ticker": "SPY", "open": 588.0, "high": 590.0, "low": 587.0, "close": 589.0, "volume": 100.0},
            {"day": pd.Timestamp("2026-12-29", tz="UTC"), "ticker": "SPY", "open": 589.0, "high": 591.0, "low": 588.0, "close": 590.0, "volume": 100.0},
        ]
    ).to_parquet(cache_path, index=False)
    yahoo_called: list[str] = []

    def _truncated_fz(_tickers, **_kw):
        return pd.DataFrame(
            [{"day": pd.Timestamp("2026-12-29", tz="UTC"), "ticker": "SPY", "open": 589.0, "high": 591.0, "low": 588.0, "close": 590.0, "volume": 100.0}]
        )

    def _yf_fallback(_client, ticker, **_kw):
        yahoo_called.append(ticker)
        return (
            [
                {"day": pd.Timestamp("2026-12-28", tz="UTC"), "ticker": ticker, "open": 588.0, "high": 590.0, "low": 587.0, "close": 589.0, "volume": 100.0},
                {"day": pd.Timestamp("2026-12-29", tz="UTC"), "ticker": ticker, "open": 589.0, "high": 591.0, "low": 588.0, "close": 590.0, "volume": 100.0},
            ],
            False,
        )

    monkeypatch.setenv("HL_FINZDATA_PRIMARY_MARKET_FEED", "true")
    monkeypatch.setenv("FINZDATA_API_KEY", "fz_test_key_1234567890")
    monkeypatch.setattr("hl_quant.alpha.forward_paper.market_feeds.fetch_finzdata_daily_bars_for_yf_tickers", _truncated_fz)
    monkeypatch.setattr("hl_quant.alpha.forward_paper.market_feeds._fetch_yf_consistent", _yf_fallback)
    combined, _marks, health = fetch_yf_daily_cached(tmp_path, ["SPY"], now_utc=NOW)
    assert yahoo_called == ["SPY"]
    assert "finzdata_tickers" not in health
    assert len(combined[combined["ticker"] == "SPY"]) == 2

    # 2. Deadline stops FinzData ticker loop immediately when budget is exhausted.
    seen: list[str] = []

    def _slow_fetch(path: str, params: dict[str, Any]) -> Any:
        seen.append(str(params.get("symbol")))
        return {"rows": [{"date": "2026-12-29", "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}]}

    clock = iter([100.0, 100.1, 200.0, 200.0])
    monkeypatch.setattr("hl_quant.data.finzdata_feed.time.monotonic", lambda: next(clock))
    out = fetch_finzdata_daily_bars_for_yf_tickers(
        ["SPY", "QQQ", "IWM"],
        start_date="2026-12-01",
        end_date="2026-12-30",
        api_key="fz_test_key_1234567890",
        endpoint_fetcher=_slow_fetch,
        max_total_s=1.0,
    )
    assert seen == ["SPY"]
    assert set(out["ticker"]) == {"SPY"}

    # 3. Malformed bar dates are skipped instead of crashing Yahoo fallback.
    def _bad_date_fetch(path: str, params: dict[str, Any]) -> Any:
        return {
            "rows": [
                {"date": "2026-12-32", "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0},
                {"date": "2026-12-29", "open": 2.0, "high": 2.0, "low": 2.0, "close": 2.0, "volume": 1.0},
            ]
        }

    bad_out = fetch_finzdata_daily_bars_for_yf_tickers(
        ["SPY"],
        start_date="2026-12-01",
        end_date="2026-12-30",
        api_key="fz_test_key_1234567890",
        endpoint_fetcher=_bad_date_fetch,
    )
    assert len(bad_out) == 1
    assert bad_out["close"].iloc[0] == pytest.approx(2.0)


def test_finzdata_scheduler_job_is_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HL_FINZDATA_FEED_ENABLED", raising=False)
    monkeypatch.delenv("FINZDATA_API_KEY", raising=False)
    default_names = [s.name for s in build_job_specs()]
    assert "finzdata_feed_daily" not in default_names

    monkeypatch.setenv("HL_FINZDATA_FEED_ENABLED", "true")
    monkeypatch.delenv("FINZDATA_API_KEY", raising=False)
    opt_in = _apply_optional_v2_scheduler_jobs(build_job_specs())
    fz = next(s for s in opt_in if s.name == "finzdata_feed_daily")
    assert fz.readonly is True
    assert fz.cron_expr == "50 21 * * *"
    ok, reason = fz.is_enabled()
    assert ok is False and "FINZDATA_API_KEY" in reason

    monkeypatch.setenv("FINZDATA_API_KEY", "fz_test_key_1234567890")
    ok2, reason2 = fz.is_enabled()
    assert ok2 is True and reason2 == "active"
    assert "finzdata_feed_daily" in JOB_SCHEDULE_BY_NAME


def test_finzdata_live_schemas_and_mcp_model_fallback(tmp_path: Path) -> None:
    def _live_like_fetch(path: str, params: dict[str, Any]) -> Any:
        if path == "/v1/model/latest":
            raise FinzDataApiError("HTTP 403 on /v1/model/latest", status_code=403, kind="plan_restricted")
        if path == "/v1/crypto/flows":
            raise FinzDataApiError("HTTP 403 on /v1/crypto/flows", status_code=403, kind="plan_restricted")
        if path == "/v1/index/bars":
            sym = params["symbol"]
            return {"data": [{"symbol": sym, "ts": "2026-12-29", "open": 15.0, "high": 16.0, "low": 14.5, "close": 15.57}]}
        if path == "/v1/short_interest":
            tk = params["ticker"]
            return {"data": [{"settlement_date": "2026-12-15", "ticker": tk, "days_to_cover": 6.2 if tk == "MSTR" else 1.8}]}
        return {"data": []}

    def _mock_mcp_model() -> dict[str, Any]:
        return {
            "model": "FinzData Quantitative Model",
            "labels": {
                "credit_direction": {"label": "FLAT"},
                "credit_stress": {"label": "BENIGN"},
                "fincond_direction": {"label": "FLAT"},
                "growth_level": {"label": "BELOW_TREND"},
                "inflation_direction": {"label": "RISING"},
                "liquidity_direction": {"label": "FLAT"},
            },
            "stress": {"asof": "2026-12-29", "prob_stressed": 0.993247},
            "provenance": {"as_of": "2026-12-30"},
        }

    snap = run_finzdata_feed_sync(
        tmp_path,
        now_utc=NOW,
        max_tickers=10,
        endpoint_fetcher=_live_like_fetch,
        mcp_model_fetcher=_mock_mcp_model,
        environ={"FINZDATA_API_KEY": "fz_test_key_1234567890"},
    )
    assert snap["datasets_status"]["model_latest"]["status"] == "ok"
    assert snap["datasets_status"]["model_latest"]["source"] == "mcp"
    assert snap["macro_model"]["market_stress_prob"] == pytest.approx(0.993247)
    assert snap["macro_model"]["risk_off_count"] == 3
    assert snap["index_latest"]["VIX"] == pytest.approx(15.57)
    assert "MSTR" in snap["short_interest_summary"]["high_si_tickers"]
    assert (tmp_path / "hl_finzdata_feed" / "model_latest.json").is_file()
    assert (tmp_path / "hl_finzdata_feed" / "vintage" / "model_latest" / "2026-12-30.json").is_file()

    # fetch_finzdata_daily_bars_for_yf_tickers also parses the live ``ts`` date column.
    bars = fetch_finzdata_daily_bars_for_yf_tickers(
        ["^VIX"],
        start_date="2026-12-01",
        end_date="2026-12-30",
        api_key="fz_test_key_1234567890",
        endpoint_fetcher=_live_like_fetch,
    )
    assert len(bars) == 1
    assert bars["ticker"].iloc[0] == "^VIX"
    assert bars["close"].iloc[0] == pytest.approx(15.57)

    # Stress-prob-only payload (no regime labels) must preserve risk_off_count=None so filter still de-risks.
    from hl_quant.data.finzdata_feed import _extract_model_summary

    stress_only = _extract_model_summary({"stress_prob": 0.99}, fallback_date="2026-12-30")
    assert stress_only["market_stress_prob"] == pytest.approx(0.99)
    assert stress_only["risk_off_count"] is None
    filt = evaluate_finzdata_macro_scale(macro_snapshot=stress_only)
    assert filt["triggered"] is True
    assert filt["scale"] == pytest.approx(0.65)


def test_finzdata_futures_roots_and_hip3_short_squeeze_helper() -> None:
    assert "MET" in DEFAULT_FUTURES_ROOTS
    assert "ETH" not in DEFAULT_FUTURES_ROOTS

    snap = {
        "updated_at_utc": NOW.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "short_interest_summary": {"high_si_tickers": ["BABA", "HIMS"]},
    }
    assert is_high_short_interest_symbol(None, "BABA") == (False, "")
    assert is_high_short_interest_symbol(snap, "BABA", now_ms=NOW_MS) == (True, "finzdata_high_si")
    assert is_high_short_interest_symbol(snap, "baba", now_ms=NOW_MS) == (True, "finzdata_high_si")
    assert is_high_short_interest_symbol(snap, "NVDA", now_ms=NOW_MS) == (False, "")
    stale_ms = NOW_MS + int(100 * 3_600_000)
    assert is_high_short_interest_symbol(snap, "BABA", now_ms=stale_ms, max_age_hours=96.0) == (False, "")

    from hl_quant.apps.hip3.config import Hip3PaperConfig

    cfg_off = Hip3PaperConfig()
    assert "enable_finzdata_short_squeeze_guard" not in cfg_off.to_dict()
    assert "finzdata_snapshot_max_age_hours" not in cfg_off.to_dict()
    cfg_on = Hip3PaperConfig(enable_finzdata_short_squeeze_guard=True, finzdata_snapshot_max_age_hours=48.0)
    assert cfg_on.to_dict()["enable_finzdata_short_squeeze_guard"] is True
    assert cfg_on.to_dict()["finzdata_snapshot_max_age_hours"] == pytest.approx(48.0)


def test_finzdata_digest_section_and_doctor_check(tmp_path: Path) -> None:
    from hl_quant.apps.daily_digest import format_daily_digest_html, run_daily_digest
    from hl_quant.diagnostics.reconciliation import build_doctor_diagnostics_payload

    # Absent FinzData feed leaves digest snapshot & doctor checks untouched.
    res_empty = run_daily_digest(data_root=tmp_path, classic_models=(), crypto_models=(), notify=False)
    assert "finzdata" not in res_empty["snapshot"]
    assert "FinzData:" not in res_empty["html"]
    doc_empty = build_doctor_diagnostics_payload(data_root=tmp_path)
    assert all(c["check_id"] != "finzdata_feed_health" for c in doc_empty["checks"])

    # Populated feed renders Telegram bullet and OK doctor check.
    feed_dir = tmp_path / "hl_finzdata_feed"
    fresh_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    snap_doc = {
        "schema": "hl_finzdata_feed_v1",
        "status": "partial",
        "updated_at_utc": fresh_utc,
        "as_of_date": "2026-12-30",
        "macro_model": {"macro_quadrant": "STAGFLATION", "market_stress_prob": 0.9932, "risk_off_count": 3},
        "gex_summary": {"spx_net_gex_bn": -35.2},
        "index_latest": {"SKEW": 150.0},
        "short_interest_summary": {"high_si_tickers": ["BABA", "HIMS"]},
        "errors_count": 0,
    }
    write_json_atomic(feed_dir / "snapshot.json", snap_doc)
    (feed_dir / "published_strategies.json").write_text('[{"strategy_id": "s1"}]', encoding="utf-8")
    (feed_dir / "verified_records.json").write_text('[{"strategy_id": "s1"}, {"strategy_id": "s2"}]', encoding="utf-8")

    res_pop = run_daily_digest(data_root=tmp_path, classic_models=(), crypto_models=(), notify=False)
    fz = res_pop["snapshot"]["finzdata"]
    assert fz["macro_quadrant"] == "STAGFLATION"
    assert fz["macro_filter_triggered"] is True
    assert fz["published_count"] == 1
    assert fz["verified_count"] == 2
    html_out = format_daily_digest_html(res_pop["snapshot"])
    assert "FinzData:" in html_out
    assert "STAGFLATION" in html_out
    assert "Verified 2 / Hub 1" in html_out
    assert "BABA, HIMS" in html_out

    doc_ok = build_doctor_diagnostics_payload(data_root=tmp_path)
    fz_ok = next(c for c in doc_ok["checks"] if c["check_id"] == "finzdata_feed_health")
    assert fz_ok["status"] == "OK"

    # Stale (>36h) snapshot flips doctor check to WARN.
    stale_utc = (datetime.now(timezone.utc) - timedelta(hours=40)).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_json_atomic(feed_dir / "snapshot.json", {**snap_doc, "updated_at_utc": stale_utc})
    doc_stale = build_doctor_diagnostics_payload(data_root=tmp_path)
    fz_warn = next(c for c in doc_stale["checks"] if c["check_id"] == "finzdata_feed_health")
    assert fz_warn["status"] == "WARN"

    # Malformed/unreadable snapshot.json must also report WARN (never OK).
    (feed_dir / "snapshot.json").write_text("{bad json", encoding="utf-8")
    doc_bad = build_doctor_diagnostics_payload(data_root=tmp_path)
    fz_bad = next(c for c in doc_bad["checks"] if c["check_id"] == "finzdata_feed_health")
    assert fz_bad["status"] == "WARN"
