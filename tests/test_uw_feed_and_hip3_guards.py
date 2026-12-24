"""Regression tests for standalone Unusual Whales feed, immutable vintage archive, HIP-3 guards, and UW GEX forward paper."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import hl_hip3_paper as hp
from hl_quant.alpha.forward_paper.tracker import run_forward_paper_tick
from hl_quant.alpha.forward_paper.uw_gex_signal import compute_uw_gex_beta_tilt_weights
from hl_quant.alpha.forward_paper.venues import MarketSnapshot
from hl_quant.data.uw_feed import (
    CRYPTO_AND_MACRO_ETF_TICKERS,
    CRYPTO_PROXY_TICKERS,
    audit_uw_vintage_revisions,
    build_uw_feed_view,
    check_earnings_blackout,
    get_borrow_fee_pct,
    load_uw_snapshot,
    resolve_uw_ticker_universe,
    run_uw_feed_sync,
)
from hl_quant.scheduling.common import _redact_worker_error


def _flat_book(_sym: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    return ([(99.995, 500.0)], [(100.005, 500.0)])


def _make_hip3_pair(
    base: str,
    *,
    short_apr: float = 35.0,
    long_apr: float = 5.0,
    mark_px: float = 100.0,
) -> list[hip3.Hip3BuilderMarket]:
    s_rate = (short_apr / 100.0) / hip3.HOURS_PER_YEAR
    l_rate = (long_apr / 100.0) / hip3.HOURS_PER_YEAR
    return [
        hip3.Hip3BuilderMarket(
            dex="io",
            dex_full_name="IO",
            full_symbol=f"io:{base}",
            base_symbol=base,
            mark_px=mark_px,
            oracle_px=mark_px,
            basis_vs_oracle_bps=0.0,
            funding_rate_h=s_rate,
            funding_apr_pct=short_apr,
            day_vol_usd=2_000_000.0,
            oi_usd=5_000_000.0,
            only_isolated=False,
            max_leverage=10,
            growth_mode=True,
            est_taker_fee_bps=0.9,
            est_maker_fee_bps=0.3,
        ),
        hip3.Hip3BuilderMarket(
            dex="xyz",
            dex_full_name="XYZ",
            full_symbol=f"xyz:{base}",
            base_symbol=base,
            mark_px=mark_px,
            oracle_px=mark_px,
            basis_vs_oracle_bps=0.0,
            funding_rate_h=l_rate,
            funding_apr_pct=long_apr,
            day_vol_usd=2_000_000.0,
            oi_usd=5_000_000.0,
            only_isolated=False,
            max_leverage=10,
            growth_mode=True,
            est_taker_fee_bps=0.9,
            est_maker_fee_bps=0.3,
        ),
    ]


def _make_greek_df(start_day: str = "2026-07-01", days: int = 160, future_spike: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    idx = pd.date_range(start_day, periods=days, freq="D", tz="UTC")
    rows = []
    for i, d in enumerate(idx):
        for tk in CRYPTO_PROXY_TICKERS:
            base = float(1_000_000.0 + 100_000.0 * rng.standard_normal())
            if i >= days - 10:
                base += 4_000_000.0
            if future_spike and i == days - 1:
                base *= 50.0
            rows.append(
                {
                    "ticker": tk,
                    "date": d.strftime("%Y-%m-%d"),
                    "call_gamma": base,
                    "put_gamma": -0.2 * base,
                    "call_delta": 1.0,
                    "put_delta": -1.0,
                    "call_charm": 0.0,
                    "put_charm": 0.0,
                    "call_vanna": 0.0,
                    "put_vanna": 0.0,
                    "fetched_at_utc": d.strftime("%Y-%m-%dT21:45:00Z"),
                }
            )
    return pd.DataFrame(rows)


def _make_perp_daily(start_day: str = "2026-09-01", days: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    idx = pd.date_range(start_day, periods=days, freq="D", tz="UTC")
    btc_r = rng.normal(0.0, 0.025, size=days)
    btc_px = 60_000.0 * np.cumprod(1.0 + btc_r)
    rows = []
    for i, d in enumerate(idx):
        rows.append({"day": d, "coin": "BTC", "close": float(btc_px[i]), "volume": 1000.0, "quote_vol": 6e7})
    coins = ["SOL", "AVAX", "LINK", "SUI", "ARB", "OP", "DOGE", "XRP", "NEAR", "AAVE", "UNI", "INJ"]
    for ci, coin in enumerate(coins):
        beta = 0.4 + 0.16 * ci
        r = beta * btc_r + rng.normal(0.0, 0.015, size=days)
        px = 10.0 * np.cumprod(1.0 + r)
        for i, d in enumerate(idx):
            rows.append({"day": d, "coin": coin, "close": float(px[i]), "volume": 5000.0, "quote_vol": 5e5})
    return pd.DataFrame(rows)


def test_uw_feed_no_key_skips_cleanly(tmp_path: Path) -> None:
    res = run_uw_feed_sync(tmp_path, now_utc=datetime(2026, 12, 21, 21, 45, tzinfo=timezone.utc), environ={})
    assert res["status"] == "skipped_no_api_key"
    assert res["tickers_fetched"] == 0
    assert not (tmp_path / "hl_uw_feed" / "snapshot.json").exists()


def test_uw_universe_excludes_symbol_collisions(tmp_path: Path) -> None:
    hip3_dir = tmp_path / "hl_hip3_arb"
    hip3_dir.mkdir(parents=True)
    (hip3_dir / "snapshot.json").write_text(
        '{"top_tradfi_markets":[{"base_symbol":"GOLD"},{"base_symbol":"CL"},{"base_symbol":"SOXL"},{"base_symbol":"SKHX"},{"base_symbol":"XYZ100"},{"base_symbol":"UBER"}]}',
        encoding="utf-8",
    )
    proxy, equities = resolve_uw_ticker_universe(tmp_path, max_tickers=50)
    assert len(proxy) == 10
    for forbidden in ("GOLD", "CL", "SOXL", "SKHX", "XYZ100"):
        assert forbidden not in equities
    assert "UBER" in equities


def test_uw_feed_sync_and_immutable_vintage(tmp_path: Path) -> None:
    now1 = datetime(2026, 12, 21, 21, 45, tzinfo=timezone.utc)
    now2 = datetime(2026, 12, 21, 22, 30, tzinfo=timezone.utc)
    greek_seed = _make_greek_df(start_day="2026-07-01", days=160)

    def _mock_fetch_v1(path: str, _params: dict | None):
        if path.endswith("/greek-exposure"):
            tk = path.split("/")[2]
            return {"data": greek_seed[greek_seed["ticker"] == tk].to_dict(orient="records")}
        if path.startswith("/shorts/") and path.endswith("/data"):
            return {
                "data": [
                    {
                        "timestamp": "2026-12-21T15:00:00Z",
                        "fee_rate": "18.5",
                        "rebate_rate": "-14.0",
                        "short_shares_available": 250000,
                    }
                ]
            }
        if path.startswith("/earnings/"):
            return {
                "data": [
                    {
                        "report_date": "2026-12-23",
                        "report_time": "postmarket",
                        "actual_eps": None,
                        "street_mean_est": "1.25",
                        "expected_move_perc": "0.08",
                        "ending_fiscal_quarter": "2026-11-30",
                    }
                ]
            }
        return {"data": []}

    snap1 = run_uw_feed_sync(tmp_path, now_utc=now1, max_tickers=12, endpoint_fetcher=_mock_fetch_v1, environ={"UW_API_KEY": "secret-uw-token-123456789"})
    assert snap1["status"] == "ok"
    assert snap1["vintage_files_written"] == 2
    assert "secret-uw-token-123456789" not in str(snap1)
    assert snap1["by_ticker"]["COIN"]["fee_rate_pct"] == 18.5
    assert snap1["by_ticker"]["COIN"]["earnings_dates"] == ["2026-12-23"]
    assert snap1["crypto_proxy_gex"]["cp_gex_z"] is not None

    v_greek = tmp_path / "hl_uw_feed" / "vintage" / "greek_exposure" / "2026-12-21.parquet"
    v_borrow = tmp_path / "hl_uw_feed" / "vintage" / "borrow" / "2026-12-21.parquet"
    orig_greek_bytes = v_greek.read_bytes()
    orig_borrow_bytes = v_borrow.read_bytes()

    def _mock_fetch_v2(path: str, _params: dict | None):
        if path.startswith("/shorts/") and path.endswith("/data"):
            return {"data": [{"timestamp": "2026-12-21T16:00:00Z", "fee_rate": "99.9", "short_shares_available": 100}]}
        return _mock_fetch_v1(path, _params)

    snap2 = run_uw_feed_sync(tmp_path, now_utc=now2, max_tickers=12, endpoint_fetcher=_mock_fetch_v2, environ={"UW_API_KEY": "secret-uw-token-123456789"})
    assert snap2["vintage_files_written"] == 0
    assert v_greek.read_bytes() == orig_greek_bytes
    assert v_borrow.read_bytes() == orig_borrow_bytes
    # Live mutable snapshot updates, while immutable vintage archive preserves first snapshot.
    assert snap2["by_ticker"]["COIN"]["fee_rate_pct"] == 99.9


def test_secret_redaction_covers_bearer_and_uw_key() -> None:
    raw = "HTTPError: Authorization: Bearer uw_live_abcdefghijklmno123456 UW_API_KEY=mysecretvalue999"
    redacted = _redact_worker_error(raw)
    assert "uw_live_abcdefghijklmno123456" not in redacted
    assert "mysecretvalue999" not in redacted
    assert "Bearer [REDACTED]" in redacted
    assert "UW_API_KEY=[REDACTED]" in redacted


def test_hip3_uw_earnings_blackout_and_borrow_gates(tmp_path: Path) -> None:
    paper_root = tmp_path / "paper"
    state_dir = paper_root / "hl_hip3_paper"
    # Regular NY trading hour: Tuesday 2026-12-15 16:00 UTC (11:00 ET).
    t0 = int(datetime(2026, 12, 15, 16, 0, tzinfo=timezone.utc).timestamp() * 1000)
    uw_dir = paper_root / "hl_uw_feed"
    uw_dir.mkdir(parents=True)
    snap = {
        "schema": "hl_uw_feed_v1",
        "updated_at_ms": t0 - 3_600_000,
        "by_ticker": {
            "NVDA": {"fee_rate_pct": 0.4, "earnings_dates": ["2026-12-16"]},  # offset = -1d -> blocked
            "TSLA": {"fee_rate_pct": 28.0, "earnings_dates": []},  # hard-to-borrow + long_apr < 0 -> blocked
            "AAPL": {"fee_rate_pct": 0.5, "earnings_dates": ["2026-12-25"]},  # clean -> allowed
        },
    }
    import json

    (uw_dir / "snapshot.json").write_text(json.dumps(snap), encoding="utf-8")

    loaded = load_uw_snapshot(paper_root, now_ms=t0, max_age_hours=96.0)
    assert loaded is not None
    assert check_earnings_blackout(loaded, "NVDA", t0, days_before=2, days_after=1)[0] is True
    assert check_earnings_blackout(loaded, "AAPL", t0, days_before=2, days_after=1)[0] is False
    assert get_borrow_fee_pct(loaded, "TSLA") == 28.0

    # Ensure stale snapshot degrades cleanly to None.
    assert load_uw_snapshot(paper_root, now_ms=t0 + 200 * 3_600_000, max_age_hours=96.0) is None

    cfg = hp.Hip3PaperConfig(
        min_clean_streak=1,
        max_payback_hours=100.0,
        min_half_life_to_breakeven_ratio=0.0,
        enable_uw_earnings_blackout=True,
        enable_uw_borrow_filter=True,
        uw_max_borrow_fee_pct=15.0,
    )
    mkts = [
        *_make_hip3_pair("NVDA", short_apr=35.0, long_apr=5.0),
        *_make_hip3_pair("TSLA", short_apr=25.0, long_apr=-10.0),
        *_make_hip3_pair("AAPL", short_apr=35.0, long_apr=5.0),
    ]
    res = hp.run_hip3_paper_tick(state_dir=state_dir, cfg=cfg, now_ms=t0, markets=mkts, book_fetcher=_flat_book)
    assert res["gated_stats"]["skipped_earnings_blackout"] == 1
    assert res["gated_stats"]["skipped_uw_borrow"] == 1
    assert "AAPL" in res["state"]["positions"]
    assert "NVDA" not in res["state"]["positions"]
    assert "TSLA" not in res["state"]["positions"]
    assert res["state"]["positions"]["AAPL"]["entry_uw_borrow_fee_pct"] == 0.5


def test_uw_gex_beta_tilt_causality_and_forward_paper_isolation(tmp_path: Path) -> None:
    perp_daily = _make_perp_daily(start_day="2026-09-01", days=100)
    greek_a = _make_greek_df(start_day="2026-07-01", days=160, future_spike=False)
    greek_b = _make_greek_df(start_day="2026-07-01", days=160, future_spike=True)
    as_of = pd.Timestamp("2026-12-01T00:00:00Z")

    w_a = compute_uw_gex_beta_tilt_weights(perp_daily, greek_a, as_of_utc=as_of, gross_target=0.50, max_weight=0.10)
    w_b = compute_uw_gex_beta_tilt_weights(perp_daily, greek_b, as_of_utc=as_of, gross_target=0.50, max_weight=0.10)
    assert w_a
    assert w_a == w_b  # strict causality: future greek row cannot affect weights
    assert abs(sum(w_a.values())) < 1e-5  # dollar-neutral
    assert sum(abs(v) for v in w_a.values()) <= 0.50 + 1e-5
    assert max(abs(v) for v in w_a.values()) <= 0.10 + 1e-6

    # Persist greek_exposure.parquet and verify isolated forward-paper tick.
    uw_dir = tmp_path / "hl_uw_feed"
    uw_dir.mkdir(parents=True)
    greek_a.to_parquet(uw_dir / "greek_exposure.parquet", index=False)

    marks = {c: 10.0 for c in perp_daily["coin"].unique()}
    snap = MarketSnapshot(
        marks=marks,
        funding_hourly={c: 0.0 for c in marks},
        perp_daily=perp_daily,
        venue_daily=pd.DataFrame(columns=["day", "venue", "coin", "volume", "quote_vol"]),
        venue_health={"coinbase": {"status": "ok"}},
    )
    now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    st = run_forward_paper_tick(tmp_path, now_utc=now, fetcher=lambda _p, _dt: snap)
    assert st["isolated_from_capital"] is True
    assert st["capital_weight_pct"] == 0.0
    assert st["venue_health"]["unusual_whales"]["status"] == "ok"
    gex_cand = next(c for c in st["candidates"] if c["candidate_id"] == "UW_gex_beta_tilt_24h")
    assert gex_cand["capital_weight_pct"] == 0.0
    assert gex_cand["isolated_from_capital"] is True
    assert gex_cand["rebalance_cycles"] == 1
    assert gex_cand["active_positions"] == 10
    # Tick +24h keeps exact timestamps clean.
    st2 = run_forward_paper_tick(tmp_path, now_utc=now + timedelta(hours=24), fetcher=lambda _p, _dt: snap)
    gex_cand2 = next(c for c in st2["candidates"] if c["candidate_id"] == "UW_gex_beta_tilt_24h")
    assert gex_cand2["rebalance_cycles"] == 2


def test_uw_vintage_revision_audit_detects_vendor_changes(tmp_path: Path) -> None:
    feed_dir = tmp_path / "hl_uw_feed"
    v_gex_dir = feed_dir / "vintage" / "greek_exposure"
    v_bor_dir = feed_dir / "vintage" / "borrow"
    v_gex_dir.mkdir(parents=True)
    v_bor_dir.mkdir(parents=True)

    base_gex = pd.DataFrame(
        [
            {"ticker": "COIN", "date": "2026-12-18", "call_gamma": 100.0, "put_gamma": -20.0},
            {"ticker": "MSTR", "date": "2026-12-18", "call_gamma": 200.0, "put_gamma": -40.0},
        ]
    )
    base_bor = pd.DataFrame(
        [
            {"ticker": "COIN", "date": "2026-12-18", "fee_rate_last": 1.25, "short_shares_available_last": 500000.0},
            {"ticker": "TSLA", "date": "2026-12-18", "fee_rate_last": 0.40, "short_shares_available_last": 900000.0},
        ]
    )
    base_gex.to_parquet(v_gex_dir / "2026-12-21.parquet", index=False)
    base_bor.to_parquet(v_bor_dir / "2026-12-21.parquet", index=False)

    # Identical current tables -> 0% revision rate.
    clean = audit_uw_vintage_revisions(feed_dir, base_gex, base_bor)
    assert clean["greek_exposure"]["vintage_days"] == 1
    assert clean["greek_exposure"]["changed_rows"] == 0
    assert clean["greek_exposure"]["revision_rate_pct"] == 0.0
    assert clean["borrow"]["changed_rows"] == 0

    # Mutate 1 of 2 greek_exposure rows -> exact 50% revision rate detected.
    mut_gex = base_gex.copy()
    mut_gex.loc[mut_gex["ticker"] == "COIN", "call_gamma"] = 125.0
    rev = audit_uw_vintage_revisions(feed_dir, mut_gex, base_bor)
    assert rev["greek_exposure"]["matched_rows"] == 2
    assert rev["greek_exposure"]["changed_rows"] == 1
    assert rev["greek_exposure"]["revision_rate_pct"] == 50.0
    assert rev["greek_exposure"]["max_abs_diff"] == 25.0
    assert rev["borrow"]["changed_rows"] == 0


def test_uw_feed_view_and_overview_api(tmp_path: Path) -> None:
    import json
    from fastapi.testclient import TestClient
    from hl_quant.api.app import create_app

    # Missing snapshot -> clean unconfigured fallback.
    empty_view = build_uw_feed_view(tmp_path)
    assert empty_view["status"] == "unconfigured"
    assert empty_view["active_earnings_blackouts"] == []

    now = datetime(2026, 12, 21, 22, 0, tzinfo=timezone.utc)
    uw_dir = tmp_path / "hl_uw_feed"
    uw_dir.mkdir(parents=True)
    snap = {
        "schema": "hl_uw_feed_v1",
        "status": "ok",
        "updated_at_utc": "2026-12-21T21:45:34Z",
        "updated_at_ms": int(now.timestamp() * 1000),
        "tickers_fetched": 32,
        "errors_count": 0,
        "crypto_proxy_gex": {"as_of_date": "2026-12-20", "cp_gex_z": 0.42, "cp_gex_ema3": 0.31, "n_tickers": 10},
        "vintage_audit": {
            "greek_exposure": {"vintage_days": 3, "matched_rows": 300, "changed_rows": 0, "revision_rate_pct": 0.0, "max_abs_diff": 0.0},
            "borrow": {"vintage_days": 3, "matched_rows": 900, "changed_rows": 0, "revision_rate_pct": 0.0, "max_abs_diff": 0.0},
        },
        "by_ticker": {
            "NVDA": {"fee_rate_pct": 0.4, "borrow_date": "2026-12-21", "earnings_dates": ["2026-12-22"]},  # offset=-1 -> active blackout
            "AAPL": {"fee_rate_pct": 0.5, "borrow_date": "2026-12-21", "earnings_dates": ["2026-12-23"]},  # offset=-2 -> active blackout (NOT upcoming!)
            "MSFT": {"fee_rate_pct": 0.3, "borrow_date": "2026-12-21", "earnings_dates": ["2026-12-28"]},  # +7d -> upcoming
            "TSLA": {"fee_rate_pct": 22.5, "borrow_date": "2026-12-21", "earnings_dates": []},
            "MSTR": {"fee_rate_pct": 35.0, "borrow_date": "2026-12-21", "earnings_dates": []},
        },
    }
    (uw_dir / "snapshot.json").write_text(json.dumps(snap), encoding="utf-8")

    view = build_uw_feed_view(tmp_path, now_utc=now, max_borrow_fee_pct=15.0)
    assert view["status"] == "ok"
    assert [b["ticker"] for b in view["active_earnings_blackouts"]] == ["AAPL", "NVDA"]
    assert [u["ticker"] for u in view["upcoming_earnings"]] == ["MSFT"]
    assert [h["ticker"] for h in view["hard_to_borrow_tickers"]] == ["MSTR", "TSLA"]

    app = create_app(data_root=tmp_path)
    resp = TestClient(app).get("/api/v1/overview?include=summary")
    assert resp.status_code == 200
    body = resp.json()
    assert body["uw_feed_summary"]["status"] == "ok"
    assert body["uw_feed_summary"]["crypto_proxy_gex"]["cp_gex_z"] == 0.42


def test_uw_feed_fetches_crypto_and_macro_etfs_without_polluting_proxy_gex(tmp_path: Path) -> None:
    now = datetime(2026, 12, 21, 21, 45, tzinfo=timezone.utc)
    all_tks = (*CRYPTO_PROXY_TICKERS, *CRYPTO_AND_MACRO_ETF_TICKERS)
    rng = np.random.default_rng(19)
    idx = pd.date_range("2026-07-01", periods=160, freq="D", tz="UTC")
    greek_rows: dict[str, list[dict]] = {}
    for tk in all_tks:
        is_etf = tk in CRYPTO_AND_MACRO_ETF_TICKERS
        rows = []
        for i, d in enumerate(idx):
            val = float(1_000_000.0 + 100_000.0 * rng.standard_normal())
            if i >= 150:
                val += -3_500_000.0 if is_etf else 3_500_000.0
            rows.append(
                {
                    "date": d.strftime("%Y-%m-%d"),
                    "call_gamma": val,
                    "put_gamma": -0.1 * val,
                    "call_delta": 1.0,
                    "put_delta": -1.0,
                    "call_charm": 0.0,
                    "put_charm": 0.0,
                    "call_vanna": 0.0,
                    "put_vanna": 0.0,
                }
            )
        greek_rows[tk] = rows

    requested_greek: list[str] = []
    requested_earnings: list[str] = []

    def _mock_fetch(path: str, _params: dict | None):
        if path.endswith("/greek-exposure"):
            tk = path.split("/")[2]
            requested_greek.append(tk)
            return {"data": greek_rows.get(tk, [])}
        if path.startswith("/earnings/"):
            requested_earnings.append(path.split("/")[2])
            return {"data": []}
        return {"data": []}

    snap = run_uw_feed_sync(tmp_path, now_utc=now, max_tickers=12, endpoint_fetcher=_mock_fetch, environ={"UW_API_KEY": "secret-etf-test-token"})
    assert set(requested_greek) == set(all_tks)
    assert len(requested_greek) == 15
    # ETFs must NOT be polled on /earnings/
    for etf in CRYPTO_AND_MACRO_ETF_TICKERS:
        assert etf not in requested_earnings
    assert snap["crypto_proxy_gex"]["cp_gex_z"] > 0.0
    assert snap["etf_gex"]["crypto_etf_gex_z"] < 0.0
    assert snap["etf_gex"]["macro_etf_gex_z"] < 0.0
    assert set(snap["etf_gex"]["by_etf"].keys()) == set(CRYPTO_AND_MACRO_ETF_TICKERS)


def test_doctor_uw_vintage_integrity_check_and_anomaly(tmp_path: Path) -> None:
    import json
    from hl_quant.diagnostics.reconciliation import build_doctor_diagnostics_payload

    # 1. No hl_uw_feed/snapshot.json -> check omitted (keeps 10 legacy baseline checks intact).
    doc_empty = build_doctor_diagnostics_payload(tmp_path)
    # An empty data root adds DATA_FRESHNESS (WARN) on top of them.
    assert doc_empty["summary"]["total_checks"] == 11
    assert all(c["check_id"] != "uw_vintage_integrity" for c in doc_empty["checks"])

    # 2. Clean snapshot with 0.0% revision rate -> OK check, no anomaly.
    uw_dir = tmp_path / "hl_uw_feed"
    uw_dir.mkdir(parents=True)
    snap_ok = {
        "schema": "hl_uw_feed_v1",
        "status": "ok",
        "updated_at_utc": "2026-12-21T21:45:34Z",
        "vintage_audit": {
            "greek_exposure": {"vintage_days": 5, "matched_rows": 500, "changed_rows": 0, "revision_rate_pct": 0.0, "max_abs_diff": 0.0},
            "borrow": {"vintage_days": 5, "matched_rows": 1500, "changed_rows": 0, "revision_rate_pct": 0.0, "max_abs_diff": 0.0},
        },
        "by_ticker": {},
    }
    (uw_dir / "snapshot.json").write_text(json.dumps(snap_ok), encoding="utf-8")
    doc_ok = build_doctor_diagnostics_payload(tmp_path)
    chk_ok = next(c for c in doc_ok["checks"] if c["check_id"] == "uw_vintage_integrity")
    assert chk_ok["status"] == "OK"
    assert not any(a.get("id") == "uw_vintage_integrity" for a in doc_ok["active_anomalies"])

    # 3. Vendor revision > 0.5% -> WARN check AND warning anomaly surfaced.
    snap_warn = dict(snap_ok)
    snap_warn["vintage_audit"] = {
        "greek_exposure": {"vintage_days": 5, "matched_rows": 500, "changed_rows": 12, "revision_rate_pct": 2.4, "max_abs_diff": 12345.0},
        "borrow": {"vintage_days": 5, "matched_rows": 1500, "changed_rows": 0, "revision_rate_pct": 0.0, "max_abs_diff": 0.0},
    }
    (uw_dir / "snapshot.json").write_text(json.dumps(snap_warn), encoding="utf-8")
    doc_warn = build_doctor_diagnostics_payload(tmp_path)
    chk_warn = next(c for c in doc_warn["checks"] if c["check_id"] == "uw_vintage_integrity")
    assert chk_warn["status"] == "WARN"
    assert any(a.get("id") == "uw_vintage_integrity" for a in doc_warn["active_anomalies"])
