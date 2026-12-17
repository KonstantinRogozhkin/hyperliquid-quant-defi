"""Regression and performance parity tests for worker & analytics speedups."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import threading
import time
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_xs_meta_combiner as xsmc
from hl_quant import hl_xsec_alpha_paper as xsec

ROOT = Path(__file__).resolve().parents[1]


def _load_carry_risk_monitor():
    path = ROOT / "scripts/analytics/run_hl_carry_risk_monitor.py"
    spec = importlib.util.spec_from_file_location("run_hl_carry_risk_monitor_speedup_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- 1. Parallel carry risk monitor


def test_carry_risk_monitor_runs_concurrently_and_preserves_order(tmp_path: Path) -> None:
    crm = _load_carry_risk_monitor()
    expected_order = [sid for sid, _ in crm.build_sleeve_commands(ROOT, tmp_path)]
    assert len(expected_order) == 4

    barrier = threading.Barrier(len(expected_order), timeout=3.0)
    # Deliberately sleep longer for earlier sleeves so completion order is reversed
    sleep_by_script = {
        "run_hl_spot_perp_paper_tick.py": 0.16,
        "run_hl_cross_dex_paper_tick.py": 0.12,
        "run_hl_hip3_paper_tick.py": 0.08,
        "run_hl_cex_dex_paper_tick.py": 0.04,
    }
    completion_order: list[str] = []
    lock = threading.Lock()

    def fake_runner(cmd: list[str], **_kwargs: Any) -> SimpleNamespace:
        # Proves true concurrency: sequential execution would deadlock and raise BrokenBarrierError.
        barrier.wait()
        script_name = Path(cmd[1]).name
        time.sleep(sleep_by_script.get(script_name, 0.05))
        with lock:
            completion_order.append(script_name)
        if "hip3" in script_name:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=10)
        if "cross_dex" in script_name:
            return SimpleNamespace(returncode=2, stdout="", stderr="venue_err")
        return SimpleNamespace(returncode=0, stdout=f'{{"script":"{script_name}"}}', stderr="")

    # Concurrency is proven by the barrier: a sequential run can never release it and fails with
    # BrokenBarrierError. No wall-clock bound: shared CI runners made one flaky (0.63s > 0.35s).
    payload = crm.run_carry_risk_monitor(root=ROOT, data_root=tmp_path, timeout_s=10.0, runner=fake_runner)
    assert [s["sleeve"] for s in payload["sleeves"]] == expected_order
    assert payload["errors_count"] == 2
    assert payload["status"] == "partial_error"
    by_sleeve = {s["sleeve"]: s for s in payload["sleeves"]}
    assert by_sleeve["spot_perp_paper"]["ok"] is True
    assert by_sleeve["cex_dex_paper"]["ok"] is True
    assert by_sleeve["cross_dex_paper"]["ok"] is False
    assert by_sleeve["cross_dex_paper"]["error"] == "venue_err"
    assert by_sleeve["hip3_paper"]["ok"] is False
    assert by_sleeve["hip3_paper"]["error"] == "timeout_after_10s"
    assert (tmp_path / "hl_carry_risk_monitor/latest.json").is_file()
    # Ensure no lingering atomic temp files
    assert not list((tmp_path / "hl_carry_risk_monitor").glob("*.tmp*"))


# --------------------------------------------------------------------------- 2. Shared incremental candle + funding cache & concurrent fetch


def test_candles_and_funding_caches_cold_warm_incremental_and_expansion(tmp_path: Path) -> None:
    hour_ms = xsec.MS_PER_HOUR
    # Mid-hour timestamp (35 minutes past the hour) to verify freshness even when latest bar open is < end_ms - 10m
    base_hour = 1_796_500_800_000  # divisible by 3_600_000
    now_ms = base_hour + 35 * 60_000

    candle_calls: list[dict[str, Any]] = []
    funding_calls: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        req_type = body.get("type")
        if req_type == "candleSnapshot":
            r = body["req"]
            candle_calls.append(r)
            s_t = (int(r["startTime"]) // hour_ms) * hour_ms
            e_t = int(r["endTime"])
            rows = []
            t = s_t
            while t <= e_t:
                rows.append({"t": t, "T": t + hour_ms - 1, "o": "100", "h": "101", "l": "99", "c": "100.5", "v": "1000"})
                t += hour_ms
            return httpx.Response(200, json=rows)
        if req_type == "fundingHistory":
            funding_calls.append(body)
            s_t = ((int(body["startTime"]) + hour_ms - 1) // hour_ms) * hour_ms
            e_t = int(body["endTime"])
            rows = []
            t = s_t
            while t <= e_t and len(rows) < 500:
                rows.append({"time": t, "fundingRate": "0.00004"})
                t += hour_ms
            return httpx.Response(200, json=rows)
        return httpx.Response(404, json={})

    c_dir = tmp_path / "xsec_candle_cache"
    f_dir = tmp_path / "xsec_funding_cache"
    start_192 = now_ms - 192 * hour_ms

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        # 1. Cold fetch populates both caches
        c1 = xsec.fetch_hypercore_candles_cached(client, "BTC", start_192, now_ms, cache_dir=c_dir)
        f1 = xsec.fetch_hypercore_funding_history_paginated(client, "BTC", start_192, now_ms, cache_dir=f_dir)
        assert len(c1) >= 192
        assert len(f1) >= 191
        assert len(candle_calls) == 1
        assert len(funding_calls) == 1
        assert (c_dir / "BTC.json").is_file()
        assert (f_dir / "BTC.json").is_file()

        # 2. Warm fetch 5 minutes later (within default 10m fresh_ttl_ms) -> ZERO HTTP calls!
        candle_calls.clear()
        funding_calls.clear()
        now_warm = now_ms + 5 * 60_000
        c2 = xsec.fetch_hypercore_candles_cached(client, "BTC", now_warm - 192 * hour_ms, now_warm, cache_dir=c_dir)
        f2 = xsec.fetch_hypercore_funding_history_paginated(client, "BTC", now_warm - 192 * hour_ms, now_warm, cache_dir=f_dir)
        assert len(candle_calls) == 0
        assert len(funding_calls) == 0
        assert len(c2) == len(c1)
        assert len(f2) == len(f1)

        # 3. Incremental tail fetch 2 hours later -> single small tail request (not full 192h)
        now_later = now_ms + 2 * hour_ms
        c3 = xsec.fetch_hypercore_candles_cached(client, "BTC", now_later - 192 * hour_ms, now_later, cache_dir=c_dir)
        f3 = xsec.fetch_hypercore_funding_history_paginated(client, "BTC", now_later - 192 * hour_ms, now_later, cache_dir=f_dir)
        assert len(candle_calls) == 1
        assert len(funding_calls) == 1
        assert int(candle_calls[0]["startTime"]) >= base_hour - 2 * hour_ms
        assert int(funding_calls[0]["startTime"]) >= base_hour - 2 * hour_ms
        assert max(int(r["t"]) for r in c3) == base_hour + 2 * hour_ms
        assert max(int(r["time"]) for r in f3) == base_hour + 2 * hour_ms

        # 4. Lookback expansion (768h > cached 192h) fetches full history, then shorter 192h hits cache with 0 HTTP
        candle_calls.clear()
        funding_calls.clear()
        c4 = xsec.fetch_hypercore_candles_cached(client, "BTC", now_later - 768 * hour_ms, now_later, cache_dir=c_dir)
        f4 = xsec.fetch_hypercore_funding_history_paginated(client, "BTC", now_later - 768 * hour_ms, now_later, cache_dir=f_dir)
        assert len(c4) >= 768
        assert len(f4) >= 767
        assert len(candle_calls) == 1
        assert len(funding_calls) == 2  # 500 + ~268

        candle_calls.clear()
        funding_calls.clear()
        c5 = xsec.fetch_hypercore_candles_cached(client, "BTC", now_later - 192 * hour_ms, now_later + 60_000, cache_dir=c_dir)
        f5 = xsec.fetch_hypercore_funding_history_paginated(client, "BTC", now_later - 192 * hour_ms, now_later + 60_000, cache_dir=f_dir)
        assert len(candle_calls) == 0
        assert len(funding_calls) == 0
        assert len(c5) >= 192
        assert len(f5) >= 191


def test_cache_reads_legacy_list_format_and_concurrent_writes_never_collide(tmp_path: Path) -> None:
    hour_ms = xsec.MS_PER_HOUR
    now_ms = 1_796_500_800_000
    c_dir = tmp_path / "xsec_candle_cache"
    f_dir = tmp_path / "xsec_funding_cache"
    c_dir.mkdir(parents=True)
    f_dir.mkdir(parents=True)

    # Seed legacy plain-list cache for funding
    legacy_rows = [{"time": now_ms - h * hour_ms, "fundingRate": "0.00002"} for h in range(200, -1, -1)]
    (f_dir / "ETH.json").write_text(json.dumps(legacy_rows), encoding="utf-8")

    def fail_if_called(_req: httpx.Request) -> httpx.Response:
        raise AssertionError("Expected 0 HTTP calls on fresh legacy cache hit")

    with httpx.Client(transport=httpx.MockTransport(fail_if_called)) as client:
        rows = xsec._fetch_paginated_funding_history(
            client,
            coin="ETH",
            start_ms=now_ms - 192 * hour_ms,
            end_ms=now_ms + 60_000,
            cache_dir=f_dir,
        )
        assert len(rows) >= 192

    # Concurrent writers targeting the exact same coin file simultaneously
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if body.get("type") == "candleSnapshot":
            return httpx.Response(
                200,
                json=[{"t": now_ms - h * hour_ms, "T": now_ms - h * hour_ms + hour_ms - 1, "c": "2500"} for h in range(24, -1, -1)],
            )
        return httpx.Response(
            200,
            json=[{"time": now_ms - h * hour_ms, "fundingRate": "0.00001"} for h in range(24, -1, -1)],
        )

    def worker(i: int) -> None:
        with httpx.Client(transport=httpx.MockTransport(handler)) as c:
            xsec.fetch_hypercore_candles_cached(
                c, "SOL", now_ms - 24 * hour_ms, now_ms + i * 1_000, cache_dir=c_dir, fresh_ttl_ms=0
            )
            xsec._fetch_paginated_funding_history(
                c, "SOL", now_ms - 24 * hour_ms, now_ms + i * 1_000, cache_dir=f_dir, fresh_ttl_ms=0
            )

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(worker, i) for i in range(16)]
        for fut in futs:
            fut.result()

    # Valid JSON on disk & zero leftover .tmp files
    c_parsed = json.loads((c_dir / "SOL.json").read_text(encoding="utf-8"))
    f_parsed = json.loads((f_dir / "SOL.json").read_text(encoding="utf-8"))
    assert isinstance(c_parsed, dict) and len(c_parsed["rows"]) == 25
    assert isinstance(f_parsed, dict) and len(f_parsed["rows"]) == 25
    assert not list(c_dir.glob("*.tmp*"))
    assert not list(f_dir.glob("*.tmp*"))


def test_fetch_xsec_live_inputs_concurrent_when_client_none_and_shared_cache_across_sleeves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hour_ms = xsec.MS_PER_HOUR
    now_ms = 1_796_500_800_000
    coins = ["BTC", "ETH", "SOL", "AVAX", "ARB", "LINK"]

    active_lock = threading.Lock()
    active_count = 0
    max_concurrent = 0
    http_counts = {"meta": 0, "candle": 0, "funding": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal active_count, max_concurrent
        body = json.loads(req.content.decode("utf-8"))
        rtype = body.get("type")
        if rtype == "metaAndAssetCtxs":
            with active_lock:
                http_counts["meta"] += 1
            return httpx.Response(
                200,
                json=[
                    {"universe": [{"name": c} for c in coins]},
                    [
                        {
                            "markPx": "100",
                            "oraclePx": "100",
                            "openInterest": "500000",
                            "dayNtlVlm": "50000000",
                            "funding": "0.00001",
                            "impactPxs": ["99.99", "100.01"],
                        }
                        for _ in coins
                    ],
                ],
            )
        with active_lock:
            active_count += 1
            max_concurrent = max(max_concurrent, active_count)
            if rtype == "candleSnapshot":
                http_counts["candle"] += 1
            elif rtype == "fundingHistory":
                http_counts["funding"] += 1
        try:
            time.sleep(0.03)
            if rtype == "candleSnapshot":
                rows = [
                    {"t": now_ms - h * hour_ms, "T": now_ms - h * hour_ms + hour_ms - 1, "o": "100", "h": "101", "l": "99", "c": "100.2", "v": "1000"}
                    for h in range(192, -1, -1)
                ]
                return httpx.Response(200, json=rows)
            rows = [{"time": now_ms - h * hour_ms, "fundingRate": "0.00001"} for h in range(192, -1, -1)]
            return httpx.Response(200, json=rows)
        finally:
            with active_lock:
                active_count -= 1

    real_httpx_client = httpx.Client

    def make_mock_client(*_args: Any, **_kwargs: Any) -> httpx.Client:
        return real_httpx_client(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(xsec.httpx, "Client", make_mock_client)

    cfg = xsec.XSecAlphaConfig()
    f_dir = tmp_path / "xsec_funding_cache"
    c_dir = tmp_path / "xsec_candle_cache"

    # Cold fetch with client=None runs concurrently across coins
    ctxs, candles, funding = xsec.fetch_xsec_live_inputs(
        None,
        now_ms=now_ms,
        cfg=cfg,
        lookback_hours=192,
        funding_cache_dir=f_dir,
        candle_cache_dir=c_dir,
        max_workers=6,
    )
    assert set(ctxs) == set(coins)
    assert list(candles.keys()) == coins
    assert list(funding.keys()) == coins
    assert max_concurrent >= 2
    assert http_counts["candle"] == len(coins)
    assert http_counts["funding"] == len(coins)

    # Back-to-back fetch 2 minutes later (e.g. second XS sleeve or xs_meta_combiner) makes ZERO candle/funding HTTP calls!
    http_counts["candle"] = 0
    http_counts["funding"] = 0
    ctxs2, candles2, funding2 = xsec.fetch_xsec_live_inputs(
        None,
        now_ms=now_ms + 120_000,
        cfg=cfg,
        lookback_hours=192,
        funding_cache_dir=f_dir,
        candle_cache_dir=c_dir,
    )
    assert set(ctxs2) == set(coins)
    assert len(candles2) == len(coins)
    assert len(funding2) == len(coins)
    assert http_counts["candle"] == 0
    assert http_counts["funding"] == 0

    # Explicit client runs strictly sequentially (max_concurrent stays 1)
    max_concurrent = 0
    with real_httpx_client(transport=httpx.MockTransport(handler)) as explicit_client:
        xsec.fetch_xsec_live_inputs(
            explicit_client,
            now_ms=now_ms + 2 * hour_ms,
            cfg=cfg,
            lookback_hours=192,
        )
    assert max_concurrent == 1


def test_combiner_and_xsec_wire_both_caches_for_short_lookback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen_kwargs: list[dict[str, Any]] = []

    def fake_fetch(client: Any, **kwargs: Any):
        seen_kwargs.append({"client": client, **kwargs})
        return {}, {}, {}

    monkeypatch.setattr(xsec, "fetch_xsec_live_inputs", fake_fetch)
    now_ms = 1_796_500_800_000

    # Short lookback (192h <= 480h) on single sleeve MUST still pass BOTH cache dirs + client=None
    xsec.plan_xsec_alpha_tick_intents(
        state_dir=tmp_path / "hl_xsec_alpha_paper",
        cfg=xsec.XSecAlphaConfig(),
        now_ms=now_ms,
    )
    assert len(seen_kwargs) == 1
    assert seen_kwargs[0]["client"] is None
    assert seen_kwargs[0]["funding_cache_dir"] == tmp_path / "xsec_funding_cache"
    assert seen_kwargs[0]["candle_cache_dir"] == tmp_path / "xsec_candle_cache"

    # Combiner MUST pass the exact same shared cache dirs + client=None
    seen_kwargs.clear()
    xsmc.run_xs_meta_combiner_tick(
        data_root=tmp_path,
        now_ms=now_ms,
        btc_dvol_snap={"ok": False},
    )
    assert len(seen_kwargs) == 1
    assert seen_kwargs[0]["client"] is None
    assert seen_kwargs[0]["funding_cache_dir"] == tmp_path / "xsec_funding_cache"
    assert seen_kwargs[0]["candle_cache_dir"] == tmp_path / "xsec_candle_cache"


# --------------------------------------------------------------------------- 3. Analytics numerical parity


def _ref_consecutive_daily_log_returns(series: pd.Series) -> pd.Series:
    if series is None or series.empty:
        return pd.Series(dtype=float)
    clean = pd.to_numeric(series, errors="coerce")
    clean = clean[clean > 0].dropna().sort_index()
    if len(clean) < 2:
        return pd.Series(dtype=float)
    lr = np.log(clean.astype(float)).diff()
    idx_dt = pd.to_datetime(clean.index, utc=True, errors="coerce")
    if idx_dt.isna().any():
        return lr.dropna()
    day_steps = pd.Series(idx_dt, index=clean.index).diff().dt.total_seconds() / 86_400.0
    valid = day_steps.between(0.95, 1.05)
    return lr[valid].dropna()


def _ref_consecutive_daily_simple_returns(series: pd.Series) -> pd.Series:
    if series is None or series.empty:
        return pd.Series(dtype=float)
    clean = pd.to_numeric(series, errors="coerce")
    clean = clean[clean > 0].dropna().sort_index()
    if len(clean) < 2:
        return pd.Series(dtype=float)
    sr = clean.astype(float).pct_change()
    idx_dt = pd.to_datetime(clean.index, utc=True, errors="coerce")
    if idx_dt.isna().any():
        return sr.dropna()
    day_steps = pd.Series(idx_dt, index=clean.index).diff().dt.total_seconds() / 86_400.0
    valid = day_steps.between(0.95, 1.05)
    return sr[valid].dropna()


def _ref_compute_monthly_returns(
    dates_dt: list[datetime], shares: list[float], *, inception_share: float | None = None
) -> list[dict[str, Any]]:
    if len(dates_dt) != len(shares) or not dates_dt or (len(dates_dt) < 2 and inception_share is None):
        return []
    df = pd.DataFrame({"dt": dates_dt, "share": shares})
    df["year"] = [d.year for d in dates_dt]
    df["month"] = [d.month for d in dates_dt]
    month_end = df.groupby(["year", "month"], as_index=False).last().sort_values(["year", "month"])

    rows_by_year: dict[int, dict[str, Any]] = {}
    has_anchor = inception_share is not None and inception_share > 0
    prev_val = float(inception_share) if has_anchor else float(shares[0])
    first_dt = dates_dt[0]
    year_start: dict[int, float | None] = {}
    first_year = int(month_end.iloc[0]["year"])
    year_start[first_year] = prev_val if (has_anchor or (first_dt.month == 1 and first_dt.day == 1)) else None
    year_last: dict[int, float] = {}
    for row_idx, (_, rec) in enumerate(month_end.iterrows()):
        yr = int(rec["year"])
        mo = int(rec["month"])
        cur_val = float(rec["share"])
        if yr not in year_start:
            year_start[yr] = prev_val
        if yr not in rows_by_year:
            rows_by_year[yr] = {"year": yr, "months": {}, "ytd": None, "partial_first_month": None}
        if row_idx == 0 and not has_anchor and first_dt.day > 1:
            mo_cnt = int(((df["year"] == yr) & (df["month"] == mo)).sum())
            if mo_cnt < 2:
                prev_val = cur_val
                year_last[yr] = cur_val
                continue
        r_pct = ar._clean_zero(round((cur_val / prev_val - 1.0) * 100.0, 2)) if prev_val > 0 else 0.0
        prev_val = cur_val
        year_last[yr] = cur_val
        rows_by_year[yr]["months"][str(mo)] = r_pct

    if first_dt.day != 1 and first_dt.year in rows_by_year and str(first_dt.month) in rows_by_year[first_dt.year]["months"]:
        rows_by_year[first_dt.year]["partial_first_month"] = str(first_dt.month)

    for yr, entry in rows_by_year.items():
        base = year_start.get(yr)
        if base is not None and base > 0:
            entry["ytd"] = ar._clean_zero(round((year_last[yr] / base - 1.0) * 100.0, 2))

    return [rows_by_year[y] for y in sorted(rows_by_year.keys(), reverse=True)]


def test_consecutive_daily_returns_parity_across_edge_cases() -> None:
    cases: list[pd.Series] = [
        # Empty & single point
        pd.Series(dtype=float),
        pd.Series([1.0], index=["2026-09-01"]),
        # Normal + multi-day gap + unsorted index
        pd.Series(
            [1.02, 1.0, 1.05, 1.04, 1.08],
            index=["2026-09-02", "2026-09-01", "2026-09-05", "2026-09-04", "2026-09-06"],
        ),
        # Negative, zero, NaN, and string-encoded values
        pd.Series(
            ["1.0", "0.0", "-0.5", "1.02", None, "bad", "1.03", "1.04"],
            index=[
                "2026-09-01",
                "2026-09-02",
                "2026-09-03",
                "2026-09-04",
                "2026-09-05",
                "2026-09-06",
                "2026-09-07",
                "2026-09-08",
            ],
        ),
        # DST spring-forward (23h = 0.958d) and fall-back (25h = 1.042d) in America/New_York
        pd.Series(
            [1.0, 1.01, 1.03, 1.02, 1.05],
            index=pd.date_range("2026-03-07", periods=5, freq="D", tz="America/New_York"),
        ),
        pd.Series(
            [1.0, 0.99, 1.02, 1.04, 1.03],
            index=pd.date_range("2026-10-31", periods=5, freq="D", tz="America/New_York"),
        ),
        # Intraday ISO timestamps crossing midnight (only 2h apart -> MUST be masked out!)
        pd.Series(
            [1.0, 1.01, 1.02],
            index=["2026-09-01T23:00:00Z", "2026-09-02T01:00:00Z", "2026-09-03T01:00:00Z"],
        ),
        # Non-date string index fallback
        pd.Series([1.0, 1.05, 1.10], index=["a", "b", "c"]),
    ]

    for ser in cases:
        got_lr = ar._consecutive_daily_log_returns(ser)
        ref_lr = _ref_consecutive_daily_log_returns(ser)
        assert list(got_lr.index) == list(ref_lr.index)
        np.testing.assert_allclose(got_lr.to_numpy(dtype=float), ref_lr.to_numpy(dtype=float), rtol=0.0, atol=1e-12)

        got_sr = ar._consecutive_daily_simple_returns(ser)
        ref_sr = _ref_consecutive_daily_simple_returns(ser)
        assert list(got_sr.index) == list(ref_sr.index)
        np.testing.assert_allclose(got_sr.to_numpy(dtype=float), ref_sr.to_numpy(dtype=float), rtol=0.0, atol=1e-12)


def test_compute_monthly_returns_and_series_performance_parity() -> None:
    def _dts(ds: list[str]) -> list[datetime]:
        return [datetime.fromisoformat(s).replace(tzinfo=timezone.utc) for s in ds]

    scenarios: list[tuple[list[datetime], list[float], float | None]] = [
        ([], [], None),
        (_dts(["2026-09-15"]), [1.01], None),
        (_dts(["2026-09-15"]), [1.01], 1.0),
        (_dts(["2026-09-15", "2026-10-31"]), [1.0, 1.04], None),
        (_dts(["2026-09-15", "2026-09-30", "2026-10-31"]), [1.0, 1.01, 1.02], None),
        (_dts(["2026-01-01", "2026-01-31", "2026-02-28"]), [1.0, 1.02, 0.99], None),
        (
            _dts(["2025-11-12", "2025-11-30", "2025-12-31", "2026-01-15", "2026-01-31", "2026-02-28"]),
            [1.0, 1.03, 1.05, 1.04, 1.08, 1.08],
            None,
        ),
        (
            _dts(["2025-11-12", "2025-11-30", "2025-12-31", "2026-01-31", "2026-02-28"]),
            [1.005, 1.03, 1.05, 1.08, 1.07],
            1.0,
        ),
        # Negative/zero base edge case + NaN mid-month
        (_dts(["2026-09-01", "2026-09-15", "2026-09-30", "2026-10-31"]), [1.0, 1.02, float("nan"), 1.05], None),
    ]

    for dates, shares, anchor in scenarios:
        got = ar.compute_monthly_returns(dates, shares, inception_share=anchor)
        ref = _ref_compute_monthly_returns(dates, shares, inception_share=anchor)
        assert got == ref

    # Multi-month series with intraday points + 3-day outage gap -> verify compute_series_performance ratios & streaks
    base = datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)
    dates_str: list[str] = []
    shares_g: list[float] = []
    val = 1.0
    for day in range(110):
        if day in (40, 41, 42):  # 3-day outage gap
            continue
        for hr in (0, 12):
            dt = base + timedelta(days=day, hours=hr)
            val *= 1.0 + (0.0018 if (day + hr) % 3 != 0 else -0.0011)
            dates_str.append(dt.isoformat())
            shares_g.append(round(val, 6))

    perf = ar.compute_series_performance(
        strategy_id="test_strat",
        name="Test Strat",
        category="xsec",
        dates=dates_str,
        gross_shares=shares_g,
        inception_share=1.0,
    )
    # Cross-check streaks and Sharpe against reference daily series
    dates_dt = [datetime.fromisoformat(s) for s in dates_str]
    daily_g = ar._daily_close_series(dates_dt, shares_g)
    ref_all_lr = _ref_consecutive_daily_log_returns(daily_g).to_numpy(dtype=float)
    exp_pos, exp_w, exp_l = ar._compute_streaks(ref_all_lr)
    assert perf["positive_days_pct"] == exp_pos
    assert perf["longest_win_streak"] == exp_w
    assert perf["longest_loss_streak"] == exp_l

    cutoff_90d = (dates_dt[-1].astimezone(timezone.utc) - pd.Timedelta(days=90)).strftime("%Y-%m-%d")
    ref_90_lr = _ref_consecutive_daily_log_returns(daily_g[daily_g.index >= cutoff_90d]).to_numpy(dtype=float)
    exp_sharpe = round((float(np.mean(ref_90_lr)) / float(np.std(ref_90_lr, ddof=1))) * math.sqrt(ar.TRADING_DAYS_PER_YEAR), 2)
    assert perf["sharpe_gross"] == exp_sharpe
