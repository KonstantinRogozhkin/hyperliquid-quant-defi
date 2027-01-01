"""Offline unit tests for ``hl_quant.apps.crowdcent``."""

from __future__ import annotations

import io
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from hl_quant.apps.crowdcent import (
    HYPERCORE_FEATURE_COLS,
    ColabRuntimeConfig,
    CrowdCentAuthError,
    CrowdCentClient,
    CrowdCentConfig,
    GrandmasterEnsemble,
    RankerEnsemble,
    augment_v3_lag_features,
    build_daily_slot_specs,
    build_macro_regime_panel,
    build_meta_residual_targets,
    compute_coin_daily_features,
    compute_ndcg_tail_weights,
    compute_recency_weights,
    compute_v4_champion_blend,
    compute_v4_high_unique_blend,
    compute_v5_champion_blend,
    compute_v5_xgb_ndcg_blend,
    compute_v6_grandmaster_blend,
    compute_v6_max_unique_blend,
    evaluate_predictions,
    fit_predict_crypto_regime,
    fit_predict_neural_set_and_tabm,
    fit_predict_track_a_v4,
    fit_predict_uncrowded_drop,
    fit_predict_xgb_ndcg,
    make_purged_walkforward_folds,
    merge_macro_features,
    ndcg_at_k,
    neutralize_predictions,
    orthogonalize_against_meta,
    partition_slots_for_colab_vms,
    rank_normalize_01,
    rank_normalize_feature_panel,
    refresh_macro_caches,
    run_daily_multi_slot_colab,
    simulate_rebalanced_ls_portfolio,
    spearman_rank_corr,
    top_bottom_spread,
    validate_submission_df,
)
from hl_quant.apps.crowdcent.features import MS_PER_HOUR, _build_btc_hourly_returns
from hl_quant.apps.crowdcent.v3_pipeline import (
    _is_auto_queued_submission,
    _submitted_slots_for_current_period,
)

pytestmark = pytest.mark.usefixtures("isolated_data_root")


def _make_parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Client tests
# ---------------------------------------------------------------------------


def test_client_sends_auth_and_strips_it_on_redirect(tmp_path: Path) -> None:
    seen_headers: list[tuple[str, str | None]] = []
    parquet_bytes = _make_parquet_bytes(pd.DataFrame({"id": ["BTC", "ETH"], "pred_10d": [0.2, 0.8]}))

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append((str(request.url), request.headers.get("Authorization")))
        if request.url.host == "crowdcent.com" and request.url.path.endswith("/meta_model/download/"):
            return httpx.Response(
                302,
                headers={"Location": "https://s3.example.com/signed/meta.parquet?sig=abc"},
            )
        if request.url.host == "s3.example.com":
            return httpx.Response(200, content=parquet_bytes)
        if request.method == "POST" and request.url.path.endswith("/submissions/"):
            return httpx.Response(202, json={"status": "queued", "slot": 1})
        return httpx.Response(404, json={"detail": "not found"})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    with CrowdCentClient(api_key="test-secret-key", http_client=http, retry_delay=0.0) as client:
        dest = tmp_path / "meta.parquet"
        client.download_meta_model(dest)
        assert dest.is_file()
        assert pd.read_parquet(dest).shape == (2, 2)

        sub_df = pd.DataFrame({"id": ["BTC", "ETH"], "pred_10d": [0.25, 0.75], "pred_30d": [0.3, 0.7]})
        receipt = client.submit_predictions(sub_df, slot=1, queue_next=True, notes="unit-test")
        assert receipt["status"] == "queued"
        assert receipt["http_status"] == 202

    api_calls = [auth for url, auth in seen_headers if url.startswith("https://crowdcent.com")]
    s3_calls = [auth for url, auth in seen_headers if url.startswith("https://s3.example.com")]
    assert api_calls and all(a == "Api-Key test-secret-key" for a in api_calls)
    assert s3_calls == [None]


def test_client_auth_error_never_leaks_key() -> None:
    secret = "super-secret-api-key-value"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"detail": f"bad key {secret}"})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    with CrowdCentClient(api_key=secret, http_client=http, retry_delay=0.0) as client:
        with pytest.raises(CrowdCentAuthError) as exc_info:
            client.get_challenge()
    assert secret not in str(exc_info.value)
    assert secret not in repr(client)


def test_client_missing_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CROWDCENT_API_KEY", raising=False)
    with pytest.raises(CrowdCentAuthError):
        CrowdCentClient()


# ---------------------------------------------------------------------------
# Metrics tests
# ---------------------------------------------------------------------------


def test_metrics_ndcg_spearman_and_orthogonality() -> None:
    rng = np.random.default_rng(7)
    n = 120
    y_true = np.linspace(0.0, 1.0, n)
    assert ndcg_at_k(y_true, y_true, k=40) == pytest.approx(1.0)
    assert ndcg_at_k(y_true, -y_true, k=40) < 0.3
    assert spearman_rank_corr(y_true, y_true) == pytest.approx(1.0)
    assert spearman_rank_corr(y_true, -y_true) == pytest.approx(-1.0)
    assert top_bottom_spread(y_true, y_true, k=20) > 0.7

    y_meta = rng.normal(size=n)
    y_pred = 0.7 * y_meta + 0.3 * rng.normal(size=n)
    resid = orthogonalize_against_meta(y_pred, y_meta)
    assert abs(float(np.corrcoef(resid, y_meta)[0, 1])) < 1e-10

    df = pd.DataFrame(
        {
            "date": [pd.Timestamp("2026-01-01")] * n,
            "target": y_true,
            "pred": y_true + 0.05 * rng.normal(size=n),
            "meta": y_meta,
        }
    )
    res = evaluate_predictions(df, pred_col="pred", target_col="target", meta_col="meta", k=40)
    assert res["n_dates"] == 1.0
    assert res["spearman"] > 0.95
    assert "unique_spearman" in res
    assert "unique_ndcg@40" in res


# ---------------------------------------------------------------------------
# Features causality & correctness tests
# ---------------------------------------------------------------------------


def _make_synthetic_hourly(n_hours: int, start_ms: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    ts = start_ms + np.arange(n_hours, dtype=np.int64) * MS_PER_HOUR
    rets = rng.normal(0.0002, 0.01, size=n_hours)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_px = np.roll(close, 1)
    open_px[0] = 100.0
    high = np.maximum(open_px, close) * (1.0 + rng.uniform(0.001, 0.01, size=n_hours))
    low = np.minimum(open_px, close) * (1.0 - rng.uniform(0.001, 0.01, size=n_hours))
    vol = rng.uniform(1000.0, 5000.0, size=n_hours)
    candles = pd.DataFrame(
        {
            "open_ms": ts,
            "close_ms": ts + MS_PER_HOUR - 1,
            "open": open_px,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
        }
    )
    funding = pd.DataFrame(
        {
            "ts_ms": ts + MS_PER_HOUR,
            "funding_rate": rng.normal(0.00002, 0.00005, size=n_hours),
        }
    )
    return candles, funding


def test_features_are_strictly_causal() -> None:
    cfg = CrowdCentConfig()
    start_ts = pd.Timestamp("2026-01-01 00:00:00")
    start_ms = int(start_ts.value // 1_000_000)
    n_hours = 40 * 24  # 40 days
    cutoff_date = pd.Timestamp("2026-02-05")
    cutoff_ms = int(cutoff_date.value // 1_000_000)

    btc_c, _ = _make_synthetic_hourly(n_hours, start_ms, seed=1)
    alt_c, alt_f = _make_synthetic_hourly(n_hours, start_ms, seed=2)

    base = compute_coin_daily_features(
        "ETH", alt_c, alt_f, _build_btc_hourly_returns(btc_c), [cutoff_date], cfg
    )

    # Corrupt all bars & funding settlements strictly at or after cutoff_ms
    alt_c_mut = alt_c.copy()
    alt_c_mut.loc[alt_c_mut["open_ms"] >= cutoff_ms, ["open", "high", "low", "close", "volume"]] *= 50.0
    alt_f_mut = alt_f.copy()
    alt_f_mut.loc[alt_f_mut["ts_ms"] > cutoff_ms, "funding_rate"] = 0.5
    btc_c_mut = btc_c.copy()
    btc_c_mut.loc[btc_c_mut["open_ms"] >= cutoff_ms, ["open", "high", "low", "close"]] *= 0.05

    mutated = compute_coin_daily_features(
        "ETH", alt_c_mut, alt_f_mut, _build_btc_hourly_returns(btc_c_mut), [cutoff_date], cfg
    )

    for col in HYPERCORE_FEATURE_COLS:
        v1 = float(base[col].iloc[0])
        v2 = float(mutated[col].iloc[0])
        assert np.isfinite(v1), f"Feature {col} should be finite after 35d history"
        assert v1 == pytest.approx(v2, abs=0.0), f"Causality violation in {col}: {v1} != {v2}"


def test_rank_normalize_feature_panel_fills_nan_with_half() -> None:
    df = pd.DataFrame(
        {
            "id": ["A", "B", "C", "D"],
            "date": [pd.Timestamp("2026-01-01")] * 4,
            "hl_clv_14d": [0.1, 0.5, 0.9, np.nan],
        }
    )
    out = rank_normalize_feature_panel(df, ["hl_clv_14d"])
    assert out["hl_clv_14d"].iloc[3] == pytest.approx(0.5)
    assert out["hl_clv_14d"].min() > 0.0
    assert out["hl_clv_14d"].max() <= 1.0


# ---------------------------------------------------------------------------
# Pipeline tests
# ---------------------------------------------------------------------------


def test_purged_walkforward_folds_enforce_gap() -> None:
    dates = list(pd.date_range("2024-01-01", "2026-06-01", freq="D"))
    folds = make_purged_walkforward_folds(dates, n_folds=4, purge_days=31, val_days=120)
    assert len(folds) == 4
    for f in folds:
        assert (f["val_start"] - f["train_end"]).days >= 31
        assert f["val_end"] >= f["val_start"]


def test_validate_submission_df_rejects_bad_inputs() -> None:
    ids = ["BTC", "ETH", "SOL"]
    good = pd.DataFrame({"id": ids, "pred_10d": [0.1, 0.5, 0.9], "pred_30d": [0.2, 0.5, 0.8]})
    validate_submission_df(good, ids)

    # NaN
    bad_nan = good.copy()
    bad_nan.loc[0, "pred_10d"] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate_submission_df(bad_nan, ids)

    # Out of (0, 1)
    bad_range = good.copy()
    bad_range.loc[0, "pred_30d"] = 1.0
    with pytest.raises(ValueError, match="strictly in"):
        validate_submission_df(bad_range, ids)

    # Missing ID
    with pytest.raises(ValueError, match="ID mismatch"):
        validate_submission_df(good.iloc[:2], ids)

    # Constant predictions
    bad_const = pd.DataFrame({"id": ids, "pred_10d": [0.5, 0.5, 0.5], "pred_30d": [0.2, 0.5, 0.8]})
    with pytest.raises(ValueError, match="constant"):
        validate_submission_df(bad_const, ids)


def test_ranker_ensemble_synthetic_fit_predict() -> None:
    rng = np.random.default_rng(12)
    n = 400
    x = pd.DataFrame(rng.uniform(0.0, 1.0, size=(n, 5)), columns=[f"feature_{i}" for i in range(5)])
    y = rank_normalize_01(x["feature_0"].to_numpy() * 2.0 - x["feature_1"].to_numpy() + 0.1 * rng.normal(size=n))
    model = RankerEnsemble(hgb_max_iter=30, hgb_max_depth=3, hgb_min_samples_leaf=15, random_seed=12)
    model.fit(x, y)
    preds = rank_normalize_01(model.predict(x))
    assert spearman_rank_corr(y, preds) > 0.85


# ---------------------------------------------------------------------------
# Fund-fit simulator & opt-in scheduler tests
# ---------------------------------------------------------------------------


def test_simulate_rebalanced_ls_portfolio_fee_monotonicity() -> None:
    dates = pd.date_range("2026-01-01", periods=60, freq="D")
    coins = ["A", "B", "C", "D", "E", "F"]
    rng = np.random.default_rng(9)
    scores = pd.DataFrame(rng.uniform(0.0, 1.0, size=(len(dates), len(coins))), index=dates, columns=coins)
    rets = pd.DataFrame(rng.normal(0.0, 0.02, size=(len(dates), len(coins))), index=dates, columns=coins)

    r_low, to_low = simulate_rebalanced_ls_portfolio(scores, rets, rebalance_days=10, top_k=2, fee_bps_one_way=1.5)
    r_high, to_high = simulate_rebalanced_ls_portfolio(scores, rets, rebalance_days=10, top_k=2, fee_bps_one_way=20.0)
    assert len(r_low) == len(dates) - 1
    assert to_low == pytest.approx(to_high)
    assert to_low > 0.0
    assert float(r_high.sum()) < float(r_low.sum())


def test_scheduler_crowdcent_daily_is_opt_in_and_gated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from hl_quant import scheduler as sched

    monkeypatch.delenv("HL_ENABLE_CROWDCENT_DAILY", raising=False)
    monkeypatch.delenv("CROWDCENT_API_KEY", raising=False)
    monkeypatch.delenv("HL_CROWDCENT_SLOT", raising=False)

    # Default build_job_specs() and optional list without flag must not include it
    base_names = {j.name for j in sched.build_job_specs()}
    assert "crowdcent_ranking_daily" not in base_names
    opt_off = {j.name for j in sched._apply_optional_v2_scheduler_jobs(sched.build_job_specs())}
    assert "crowdcent_ranking_daily" not in opt_off

    # Opt-in enabled without key -> job present, credential gate false
    monkeypatch.setenv("HL_ENABLE_CROWDCENT_DAILY", "true")
    monkeypatch.setenv("HL_CROWDCENT_SLOT", "2")
    opt_on = {j.name: j for j in sched._apply_optional_v2_scheduler_jobs(sched.build_job_specs())}
    job = opt_on["crowdcent_ranking_daily"]
    assert job.cron_expr == "15 14 * * *"
    assert job.has_required_credentials()[0] is False
    assert job.is_enabled()[0] is False

    # With API key set -> gates pass, command targets submit-daily
    monkeypatch.setenv("CROWDCENT_API_KEY", "dummy-non-empty-key")
    assert job.has_required_credentials()[0] is True
    assert job.is_enabled()[0] is True
    cmd = job.build_command(tmp_path, tmp_path / "data", False)
    assert str(tmp_path / "scripts" / "analytics" / "run_hl_crowdcent_ranking.py") in cmd
    assert "submit-daily" in cmd


# ---------------------------------------------------------------------------
# v3 Grandmaster engine tests
# ---------------------------------------------------------------------------


def test_augment_v3_lag_features_and_weights() -> None:
    rng = np.random.default_rng(5)
    n = 60
    data = {
        f"feature_{i}_lag{lg}": rng.uniform(0.0, 1.0, size=n)
        for i in (1, 2, 3)
        for lg in (0, 5, 10, 15)
    }
    df = pd.DataFrame(data)
    aug, cols = augment_v3_lag_features(df)
    assert len(cols) == 12 + 12  # 12 base + 4 lag-dynamics * 3 indices
    assert aug[cols].isna().sum().sum() == 0

    dates = pd.date_range("2024-01-01", periods=n, freq="30D")
    rec_w = compute_recency_weights(dates, half_life_days=540.0)
    assert rec_w[-1] == pytest.approx(1.0)
    assert rec_w[0] < rec_w[-1]
    assert np.all(rec_w >= 0.05)

    y = np.linspace(0.0, 1.0, n)
    tail_w = compute_ndcg_tail_weights(y, tail_power=2.0)
    assert tail_w[-1] > tail_w[n // 2]
    assert tail_w[0] > tail_w[n // 2]


def test_neutralize_predictions_reduces_top_pc_exposure() -> None:
    rng = np.random.default_rng(11)
    n = 150
    f = rng.normal(size=(n, 10))
    # Strongly aligned with first feature
    p = 2.0 * f[:, 0] + 0.1 * rng.normal(size=n)
    p_n = neutralize_predictions(p, f, proportion=0.5, n_components=5)
    c_raw = abs(float(np.corrcoef(p, f[:, 0])[0, 1]))
    c_neut = abs(float(np.corrcoef(p_n, f[:, 0])[0, 1]))
    assert c_neut < c_raw


def test_grandmaster_ensemble_synthetic_fit_predict() -> None:
    rng = np.random.default_rng(21)
    n = 360
    x = pd.DataFrame(rng.uniform(0.0, 1.0, size=(n, 6)), columns=[f"feature_{i}" for i in range(6)])
    dates = pd.date_range("2025-01-01", periods=n, freq="D")
    y = rank_normalize_01(x["feature_0"].to_numpy() * 2.0 - x["feature_1"].to_numpy() + 0.1 * rng.normal(size=n))
    gm = GrandmasterEnsemble(hgb_max_iter=25, mlp_max_iter=15, include_mlp=True, random_seed=21)
    gm.fit(x, y, dates=dates)
    heads = gm.predict_heads(x)
    assert set(heads.keys()) == {"ridge", "hgb_smooth", "hgb_deep", "hgb_ndcg", "mlp"}
    preds = gm.predict(x)
    assert spearman_rank_corr(y, preds) > 0.80


# ---------------------------------------------------------------------------
# v4 macro-vol regime & meta-residual blend tests
# ---------------------------------------------------------------------------


def test_macro_merge_and_v4_blends(tmp_path: Path) -> None:
    macro_panel = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=10, freq="D"),
            "vix_level": np.linspace(15.0, 24.0, 10),
            "vix_term_slope": np.linspace(-0.1, 0.05, 10),
            "vix_z60": np.linspace(-1.0, 1.0, 10),
            "vvix_ratio": np.full(10, 5.0),
            "skew_z60": np.zeros(10),
            "btc_dvol_z60": np.linspace(-0.5, 0.8, 10),
            "eth_btc_dvol_spread": np.full(10, 6.0),
            "dvol_chg_14d": np.full(10, -0.05),
        }
    )
    df = pd.DataFrame(
        {
            "id": ["BTC", "ETH", "SOL"],
            "date": [pd.Timestamp("2026-01-05")] * 3,
            "feature_43_lag0": [0.2, 0.5, 0.8],
            "feature_23_lag0": [0.3, 0.6, 0.9],
            "feature_25_lag0": [0.1, 0.4, 0.7],
        }
    )
    merged, added = merge_macro_features(df, macro_panel)
    assert len(added) == 8 + 6
    assert merged[added].isna().sum().sum() == 0

    # Empty macro directory returns empty frame cleanly
    empty_mp = build_macro_regime_panel(cboe_dir=tmp_path, deribit_dir=tmp_path)
    assert empty_mp.empty

    rng = np.random.default_rng(99)
    n = 40
    a10, a30 = rng.uniform(size=n), rng.uniform(size=n)
    c10, c30 = rng.uniform(size=n), rng.uniform(size=n)
    b10, b30 = rng.uniform(size=n), rng.uniform(size=n)
    ch10, ch30 = compute_v4_champion_blend(a10, a30, c10, c30, b10, b30)
    hu10, hu30 = compute_v4_high_unique_blend(a10, a30, c10, c30, b10, b30)
    for arr in (ch10, ch30, hu10, hu30):
        assert len(arr) == n
        assert np.all((arr > 0.0) & (arr < 1.0))

    ov = pd.DataFrame(
        {
            "date": [pd.Timestamp("2026-01-01")] * n,
            "target_10d": rng.uniform(size=n),
            "target_30d": rng.uniform(size=n),
            "meta_10d": rng.uniform(size=n),
            "meta_30d": rng.uniform(size=n),
        }
    )
    tgt = build_meta_residual_targets(ov)
    assert tgt["y_uniq_10d"].notna().all()
    assert tgt["y_uniq_30d"].notna().all()


def test_refresh_macro_caches_mock_and_fail_open(tmp_path: Path) -> None:
    cboe_dir = tmp_path / "cboe"
    deribit_dir = tmp_path / "deribit"
    cboe_dir.mkdir()
    deribit_dir.mkdir()

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "VIX_History.csv" in url:
            return httpx.Response(200, text="DATE,OPEN,HIGH,LOW,CLOSE\n12/20/2026,17.0,18.0,16.5,17.5\n")
        if "SKEW_History.csv" in url:
            return httpx.Response(500, text="upstream error")
        if "cdn.cboe.com" in url:
            return httpx.Response(200, text="DATE,VAL\n12/20/2026,20.0\n")
        if "deribit.com" in url:
            return httpx.Response(
                200,
                json={"result": {"data": [[1766188800000, 50.0, 52.0, 49.0, 51.0]]}},
            )
        return httpx.Response(404)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    st = refresh_macro_caches(cboe_dir=cboe_dir, deribit_dir=deribit_dir, http_client=http, max_age_hours=0.0)
    assert st["VIX_History.csv"] is True
    assert st["SKEW_History.csv"] is False
    assert st["BTC_DVOL_1D.json"] is True
    assert st["ETH_DVOL_1D.json"] is True
    assert (cboe_dir / "VIX_History.csv").is_file()
    assert not (cboe_dir / "SKEW_History.csv").exists()
    assert (deribit_dir / "BTC_DVOL_1D.json").is_file()


def test_fit_predict_track_a_v4_synthetic() -> None:
    rng = np.random.default_rng(77)
    n_dates = 10
    coins_per_date = 30
    rows = []
    for _d_i, dt in enumerate(pd.date_range("2026-01-01", periods=n_dates, freq="D")):
        f = rng.uniform(0.0, 1.0, size=(coins_per_date, 4))
        y10 = rank_normalize_01(f[:, 0] - f[:, 1] + 0.05 * rng.normal(size=coins_per_date))
        y30 = rank_normalize_01(f[:, 0] + f[:, 2] + 0.05 * rng.normal(size=coins_per_date))
        for c_i in range(coins_per_date):
            rows.append(
                {
                    "id": f"C{c_i}",
                    "date": dt,
                    "feature_0": f[c_i, 0],
                    "feature_1": f[c_i, 1],
                    "feature_2": f[c_i, 2],
                    "feature_3": f[c_i, 3],
                    "target_10d": y10[c_i],
                    "target_30d": y30[c_i],
                }
            )
    tr = pd.DataFrame(rows)
    inf = tr[tr["date"] == tr["date"].max()].reset_index(drop=True)
    cfg = CrowdCentConfig(hgb_max_iter=20, hgb_min_samples_leaf=10)
    res = fit_predict_track_a_v4(tr, inf, ["feature_0", "feature_1", "feature_2", "feature_3"], cfg)
    for key in ("pred_10d", "pred_30d", "lgb_rank_10d", "lgb_rank_30d", "v2_10d", "v2_30d"):
        arr = res[key]
        assert len(arr) == coins_per_date
        assert np.all((arr > 0.0) & (arr < 1.0))
    assert spearman_rank_corr(inf["target_10d"].to_numpy(), res["pred_10d"]) > 0.70


def test_is_auto_queued_submission_distinguishes_rollover_from_fresh() -> None:
    assert (
        _is_auto_queued_submission(
            {
                "slot": 1,
                "status": "pending",
                "prediction_file": (
                    "https://s3.example.com/submissions/355/574/queued_355_slot1.parquet?AWSAccessKeyId=abc"
                ),
            }
        )
        is True
    )
    assert (
        _is_auto_queued_submission(
            {
                "slot": 2,
                "status": "pending",
                "prediction_file": "https://s3.example.com/submissions/355/574/QUEUED_99_slot2.parquet",
            }
        )
        is True
    )
    assert _is_auto_queued_submission({"slot": 1, "status": "queued"}) is True
    assert (
        _is_auto_queued_submission(
            {
                "slot": 1,
                "status": "pending",
                "prediction_file": (
                    "https://s3.example.com/submissions/355/574/submission_slot1_nTpEdZ2.parquet?AWSAccessKeyId=abc"
                ),
            }
        )
        is False
    )
    assert _is_auto_queued_submission({"slot": 1, "status": "pending"}) is False


def test_submitted_slots_for_current_period_ignores_auto_queued_rollovers(tmp_path: Path) -> None:
    class DummyClient:
        def list_submissions(self, *, period: str = "current") -> list[dict[str, object]]:
            assert period == "current"
            return [
                {
                    "slot": 1,
                    "status": "pending",
                    "prediction_file": "https://s3.example.com/submissions/355/574/queued_355_slot1.parquet",
                },
                {
                    "slot": 2,
                    "status": "pending",
                    "prediction_file": "https://s3.example.com/submissions/355/574/submission_slot2_xyz.parquet",
                },
                {
                    "slot": 3,
                    "status": "pending",
                    "prediction_file": "https://s3.example.com/submissions/355/574/queued_355_slot3.parquet",
                },
                {
                    "slot": 3,
                    "status": "pending",
                    "prediction_file": "https://s3.example.com/submissions/355/574/submission_slot3.parquet",
                },
                {
                    "slot": 4,
                    "status": "queued",
                },
            ]

        def get_inference_data(self, release_date: str) -> dict[str, str]:
            assert release_date == "current"
            return {"release_date": "2026-12-24T14:00:54Z"}

    # Empty cache_dir proves auto-queued rollovers are ignored even without local receipt files.
    assert _submitted_slots_for_current_period(DummyClient(), tmp_path) == {2, 3}  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Colab multi-VM offload tests
# ---------------------------------------------------------------------------


def test_client_resolve_download_urls_returns_presigned_without_leaking_key() -> None:
    secret = "super-secret-cc-key"

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/training_data/3.0/download/"):
            return httpx.Response(302, headers={"Location": "https://s3.example.com/train.parquet?sig=t"})
        if path.endswith("/meta_model/download/"):
            return httpx.Response(302, headers={"Location": "https://s3.example.com/meta.parquet?sig=m"})
        if path.endswith("/inference_data/current/download/"):
            return httpx.Response(404, json={"detail": "window closed"})
        if path.endswith("/inference_data/"):
            return httpx.Response(200, json=[{"release_date": "2026-12-24T14:00:54Z"}])
        if path.endswith("/inference_data/2026-12-24/"):
            return httpx.Response(200, json={"release_date": "2026-12-24T14:00:54Z"})
        if path.endswith("/inference_data/2026-12-24/download/"):
            return httpx.Response(302, headers={"Location": "https://s3.example.com/inf_20261224.parquet?sig=i"})
        return httpx.Response(404)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    with CrowdCentClient(api_key=secret, http_client=http, retry_delay=0.0) as client:
        assert client.resolve_training_download_url("3.0") == "https://s3.example.com/train.parquet?sig=t"
        assert client.resolve_meta_model_download_url() == "https://s3.example.com/meta.parquet?sig=m"
        inf_url, inf_source = client.resolve_inference_download_url("current")
        assert inf_source == "latest"
        assert inf_url == "https://s3.example.com/inf_20261224.parquet?sig=i"
        assert secret not in inf_url


def test_partition_slots_for_colab_vms_groups_by_model_family() -> None:
    specs = build_daily_slot_specs(CrowdCentConfig(), include_experimental=True)
    two_vm = partition_slots_for_colab_vms(specs, parallel_vms=2)
    assert [[int(s["slot"]) for s in g] for g in two_vm] == [[1, 4, 5], [2, 3]]
    one_vm = partition_slots_for_colab_vms(specs, parallel_vms=1)
    assert [[int(s["slot"]) for s in g] for g in one_vm] == [[1, 2, 3, 4, 5]]


def test_run_daily_multi_slot_colab_skips_without_renting_vm_when_fresh(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from hl_quant.apps.crowdcent import colab_runner

    def _forbid_subprocess(*_a: object, **_kw: object) -> None:
        raise AssertionError("subprocess.run must not be called when all slots are fresh")

    class _FreshClient:
        def list_submissions(self, *, period: str = "current") -> list[dict[str, object]]:
            return [
                {"slot": s, "status": "pending", "prediction_file": f"https://s3.example.com/submission_slot{s}.parquet"}
                for s in (1, 2, 3, 4, 5)
            ]

        def get_inference_data(self, release_date: str) -> dict[str, str]:
            return {"release_date": "2026-12-24T14:00:54Z"}

    monkeypatch.setattr(colab_runner.subprocess, "run", _forbid_subprocess)
    cfg = CrowdCentConfig(cache_dir=tmp_path / "cc", hypercore_cache_dir=tmp_path / "cc" / "hc")
    res = run_daily_multi_slot_colab(cfg, cc_client=_FreshClient())  # type: ignore[arg-type]
    assert res["skipped"] is True
    assert res["compute_backend"] == "colab"
    assert res["already_submitted_slots"] == [1, 2, 3, 4, 5]


def test_run_daily_multi_slot_colab_offloads_never_leaks_key_and_always_stops_vm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import json
    import subprocess
    from hl_quant.apps.crowdcent import colab_runner

    secret = "SUPER_SECRET_KEY_MUST_NEVER_LEAVE_MAC"
    repo_root = tmp_path / "repo"
    (repo_root / "src" / "hl_quant").mkdir(parents=True)
    (repo_root / "src" / "hl_quant" / "__init__.py").write_text("", encoding="utf-8")

    commands: list[list[str]] = []
    submitted: list[int] = []
    expected_ids = ["BTC", "ETH", "SOL"]

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        commands.append(list(cmd))
        assert all(secret not in part for part in cmd)
        if "upload" in cmd and cmd[-1] == "/content/job_spec.json":
            spec_text = Path(cmd[-2]).read_text(encoding="utf-8")
            assert secret not in spec_text
            spec = json.loads(spec_text)
            assert spec["urls"]["training"].startswith("https://s3.example.com/")
        if "download" in cmd and cmd[-2] == "/content/work/worker_result.json":
            idx = cmd.index("download")
            sess = cmd[idx + 2]
            batch_slots = [1, 4, 5] if "-1-" in sess else [2, 3]
            payload = {
                "inference_date": "2026-12-24",
                "n_rows": 3,
                "expected_ids": expected_ids,
                "used_lightgbm": True,
                "hardware": {"gpu": "NVIDIA A100-SXM4-40GB", "cpu_count": 12, "ram_gb": 83.5},
                "wall_seconds": 12.3,
                "slots": [
                    {
                        "slot": s,
                        "preset": "v4_champion" if s == 1 else "v2",
                        "is_experimental": s != 1,
                        "neutralization": 0.0,
                        "cross_horizon": 0.15,
                        "hl_weight": 0.0,
                        "n_hl_features": 18,
                        "notes": f"slot {s}",
                        "submission_path": f"/content/work/cache/submission_slot{s}.parquet",
                    }
                    for s in batch_slots
                ],
            }
            Path(cmd[-1]).write_text(json.dumps(payload), encoding="utf-8")
        if "download" in cmd and cmd[-2].endswith(".parquet"):
            df = pd.DataFrame({"id": expected_ids, "pred_10d": [0.2, 0.5, 0.8], "pred_30d": [0.3, 0.5, 0.7]})
            df.to_parquet(Path(cmd[-1]), index=False)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    class _MockClient:
        def list_submissions(self, *, period: str = "current") -> list[dict[str, object]]:
            return []

        def resolve_training_download_url(self, version: str) -> str:
            return "https://s3.example.com/train.parquet?sig=t"

        def resolve_inference_download_url(self, release_date: str = "current") -> tuple[str, str]:
            return "https://s3.example.com/inf.parquet?sig=i", "current"

        def resolve_meta_model_download_url(self) -> str:
            return "https://s3.example.com/meta.parquet?sig=m"

        def submit_predictions(self, _path: Path, *, slot: int, **_kw: object) -> dict[str, object]:
            submitted.append(slot)
            return {"status": "pending", "slot": slot, "http_status": 201}

    monkeypatch.setattr(colab_runner.subprocess, "run", fake_run)
    cfg = CrowdCentConfig(cache_dir=tmp_path / "cc", hypercore_cache_dir=tmp_path / "cc" / "hc")
    res = run_daily_multi_slot_colab(
        cfg,
        force=True,
        include_experimental=True,
        runtime=ColabRuntimeConfig(gpu="A100", high_mem=True, parallel_vms=2, colab_bin="colab"),
        cc_client=_MockClient(),  # type: ignore[arg-type]
        repo_root=repo_root,
    )
    assert res["skipped"] is False
    assert res["used_lightgbm"] is True
    assert sorted(submitted) == [1, 2, 3, 4, 5]  # each machine's slots are sent as soon as they are ready
    assert len(res["vm_runs"]) == 2
    stop_cmds = [c for c in commands if "stop" in c]
    assert len(stop_cmds) == 2

    # Ensure `colab stop` still fires even when `colab exec` fails
    commands.clear()

    def fake_run_fail_exec(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        commands.append(list(cmd))
        if "exec" in cmd:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="boom")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(colab_runner.subprocess, "run", fake_run_fail_exec)
    with pytest.raises(RuntimeError, match="Colab exec failed"):
        run_daily_multi_slot_colab(
            cfg,
            force=True,
            include_experimental=False,
            runtime=ColabRuntimeConfig(gpu="L4", high_mem=True, parallel_vms=1, colab_bin="colab"),
            cc_client=_MockClient(),  # type: ignore[arg-type]
            repo_root=repo_root,
        )
    assert any("stop" in c for c in commands)


def test_merge_macro_features_handles_mixed_datetime_resolutions() -> None:
    macro_panel = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=5, freq="D").astype("datetime64[ns]"),
            "vix_level": np.linspace(15.0, 19.0, 5),
            "vix_term_slope": np.zeros(5),
            "vix_z60": np.zeros(5),
            "vvix_ratio": np.full(5, 5.0),
            "skew_z60": np.zeros(5),
            "btc_dvol_z60": np.zeros(5),
            "eth_btc_dvol_spread": np.full(5, 6.0),
            "dvol_chg_14d": np.zeros(5),
        }
    )
    df = pd.DataFrame(
        {
            "id": ["BTC", "ETH"],
            "date": pd.Series(["2026-01-03", "2026-01-04"], dtype="object").pipe(pd.to_datetime).astype("datetime64[us]"),
            "feature_43_lag0": [0.2, 0.8],
        }
    )
    merged, added = merge_macro_features(df, macro_panel)
    assert len(added) >= 8
    assert merged["vix_level"].tolist() == [17.0, 18.0]


def test_v5_champion_and_xgb_blends_valid_range() -> None:
    rng = np.random.default_rng(123)
    n = 50
    a10, a30 = rng.uniform(size=n), rng.uniform(size=n)
    c10, c30 = rng.uniform(size=n), rng.uniform(size=n)
    x10, x30 = rng.uniform(size=n), rng.uniform(size=n)
    ch10, ch30 = compute_v5_champion_blend(a10, a30, c10, c30)
    xg10, xg30 = compute_v5_xgb_ndcg_blend(a10, a30, c10, c30, x10, x30)
    for arr in (ch10, ch30, xg10, xg30):
        assert len(arr) == n
        assert np.all((arr > 0.0) & (arr < 1.0))


def test_fit_predict_xgb_ndcg_graceful_fallback_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    from hl_quant.apps.crowdcent import v5_gpu_models

    monkeypatch.setattr(v5_gpu_models, "has_xgboost", lambda: False)
    df = pd.DataFrame({"id": ["BTC", "ETH"], "date": [pd.Timestamp("2026-01-01")] * 2, "f0": [0.2, 0.8], "target_10d": [0.2, 0.8], "target_30d": [0.3, 0.7]})
    res = fit_predict_xgb_ndcg(df, df, ["f0"], CrowdCentConfig())
    assert res["used_xgboost"] is False
    assert res["device"] == "none"


def test_colab_smart_gpu_allocation_only_requests_gpu_for_gpu_batch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import json
    import subprocess
    from hl_quant.apps.crowdcent import colab_runner

    repo_root = tmp_path / "repo"
    (repo_root / "src" / "hl_quant").mkdir(parents=True)
    (repo_root / "src" / "hl_quant" / "__init__.py").write_text("", encoding="utf-8")
    new_cmds: dict[str, list[str]] = {}
    expected_ids = ["BTC", "ETH", "SOL"]

    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        if "new" in cmd:
            sess = cmd[cmd.index("-s") + 1]
            new_cmds[sess] = list(cmd)
        if "download" in cmd and cmd[-2] == "/content/work/worker_result.json":
            sess = cmd[cmd.index("-s") + 1]
            batch_slots = [1, 4, 5] if "-1-" in sess else [2, 3]
            payload = {
                "inference_date": "2026-12-24",
                "n_rows": 3,
                "expected_ids": expected_ids,
                "used_lightgbm": "-1-" in sess,
                "used_xgboost": "-1-" in sess,
                "xgb_device": "cuda" if "-1-" in sess else "none",
                "hardware": {"gpu": "Tesla T4" if "-1-" in sess else None},
                "wall_seconds": 10.0,
                "slots": [
                    {
                        "slot": s,
                        "preset": "v5_champion" if s == 1 else ("v5_xgb_ndcg" if s == 5 else "v4_champion"),
                        "is_experimental": s != 1,
                        "neutralization": 0.0,
                        "cross_horizon": 0.15,
                        "hl_weight": 0.0,
                        "n_hl_features": 18,
                        "notes": f"s{s}",
                        "submission_path": f"/content/work/cache/submission_slot{s}.parquet",
                    }
                    for s in batch_slots
                ],
            }
            Path(cmd[-1]).write_text(json.dumps(payload), encoding="utf-8")
        if "download" in cmd and cmd[-2].endswith(".parquet"):
            pd.DataFrame({"id": expected_ids, "pred_10d": [0.2, 0.5, 0.8], "pred_30d": [0.3, 0.5, 0.7]}).to_parquet(
                Path(cmd[-1]), index=False
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    class _MockClient:
        def resolve_training_download_url(self, version: str) -> str:
            return "https://s3.example.com/train.parquet"

        def resolve_inference_download_url(self, release_date: str = "current") -> tuple[str, str]:
            return "https://s3.example.com/inf.parquet", "current"

        def resolve_meta_model_download_url(self) -> str:
            return "https://s3.example.com/meta.parquet"

    monkeypatch.setattr(colab_runner.subprocess, "run", fake_run)
    cfg = CrowdCentConfig(cache_dir=tmp_path / "cc", hypercore_cache_dir=tmp_path / "cc" / "hc")
    res = run_daily_multi_slot_colab(
        cfg,
        force=True,
        include_experimental=True,
        predict_only=True,
        runtime=ColabRuntimeConfig(gpu="T4", high_mem=True, parallel_vms=2, colab_bin="colab"),
        cc_client=_MockClient(),  # type: ignore[arg-type]
        repo_root=repo_root,
    )
    assert res["used_xgboost"] is True
    assert res["xgb_device"] == "cuda"
    vm1_cmd = next(c for s, c in new_cmds.items() if "-1-" in s)
    vm2_cmd = next(c for s, c in new_cmds.items() if "-2-" in s)
    assert "--gpu" in vm1_cmd and "T4" in vm1_cmd
    assert "--gpu" not in vm2_cmd


def test_v6_grandmaster_and_max_unique_blends_and_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    from hl_quant.apps.crowdcent import v6_grandmaster

    rng = np.random.default_rng(321)
    n = 40
    arrs = [rng.uniform(size=n) for _ in range(10)]
    gm10, gm30 = compute_v6_grandmaster_blend(*arrs[:8])
    mu10, mu30 = compute_v6_max_unique_blend(*arrs)
    for arr in (gm10, gm30, mu10, mu30):
        assert len(arr) == n
        assert np.all((arr > 0.0) & (arr < 1.0))

    df = pd.DataFrame(
        {
            "id": ["BTC", "ETH", "SOL"],
            "date": [pd.Timestamp("2026-01-01")] * 3,
            "feature_0_lag0": [0.2, 0.5, 0.8],
            "target_10d": [0.2, 0.5, 0.8],
            "target_30d": [0.3, 0.5, 0.7],
        }
    )
    monkeypatch.setattr(v6_grandmaster, "has_torch", lambda: False)
    res_t = fit_predict_neural_set_and_tabm(df, df, ["feature_0_lag0"], CrowdCentConfig())
    assert res_t["used_torch"] is False
    assert res_t["device"] == "none"

    res_u = fit_predict_uncrowded_drop(df, None, df, ["feature_0_lag0"], CrowdCentConfig())
    assert res_u["used_uncrowded"] is False

    empty_cr = (pd.DataFrame(), [])
    monkeypatch.setattr(v6_grandmaster, "_has_lightgbm", lambda: False)
    res_cr = fit_predict_crypto_regime(df, df, ["feature_0_lag0"], CrowdCentConfig(), crypto_panel=empty_cr)
    assert res_cr["n_crypto_cols"] == 0
    assert len(res_cr["10d"]) == 3
    assert np.all((res_cr["10d"] > 0.0) & (res_cr["10d"] < 1.0))


def test_v4_ensemble_masks_nan_targets_for_lightgbm_with_recomputed_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    from hl_quant.apps.crowdcent import v4_ensemble

    fit_shapes: list[tuple[str, int, list[int] | None]] = []

    class _FakeReg:
        def __init__(self, **_kw: object) -> None:
            pass

        def fit(self, X: np.ndarray, y: np.ndarray) -> None:
            assert np.isfinite(y).all()
            fit_shapes.append(("reg", len(y), None))

        def predict(self, X: np.ndarray) -> np.ndarray:
            return np.linspace(0.1, 0.9, len(X))

    class _FakeRanker:
        def __init__(self, **_kw: object) -> None:
            pass

        def fit(self, X: np.ndarray, y: np.ndarray, group: np.ndarray | None = None) -> None:
            assert group is not None
            assert int(np.sum(group)) == len(y) == len(X)
            fit_shapes.append(("rank", len(y), [int(g) for g in group]))

        def predict(self, X: np.ndarray) -> np.ndarray:
            return np.linspace(0.2, 0.8, len(X))

    fake_lgb = types.SimpleNamespace(LGBMRegressor=_FakeReg, LGBMRanker=_FakeRanker)
    monkeypatch.setattr(v4_ensemble, "has_lightgbm", lambda: True)
    import importlib

    real_import = importlib.import_module
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, package=None: fake_lgb if name == "lightgbm" else real_import(name, package),
    )

    n_day = 22
    dates = [pd.Timestamp("2026-01-01")] * n_day + [pd.Timestamp("2026-01-02")] * n_day
    ids = [f"C{i}" for i in range(n_day)] * 2
    t10 = list(np.linspace(0.05, 0.95, 2 * n_day))
    t10[n_day + 3] = np.nan  # single NaN row on day 2
    t30 = list(np.linspace(0.05, 0.95, 2 * n_day))
    for i in range(n_day, 2 * n_day):
        t30[i] = np.nan  # entire day 2 unresolved
    tr = pd.DataFrame(
        {
            "id": ids,
            "date": dates,
            "f0": np.linspace(0.0, 1.0, len(ids)),
            "f1": np.linspace(1.0, 0.0, len(ids)),
            "target_10d": t10,
            "target_30d": t30,
        }
    )
    inf = tr.iloc[:4][["id", "date", "f0", "f1"]].copy()
    cfg = CrowdCentConfig(hgb_max_iter=5, hgb_min_samples_leaf=2)

    res = v4_ensemble.fit_predict_track_a_v4(tr, inf, ["f0", "f1"], cfg)
    assert res["used_lightgbm"] is True
    # 10d: 22 rows on day 1 + 21 rows on day 2; 30d: 22 rows on day 1 only.
    assert ("reg", 43, None) in fit_shapes
    assert ("rank", 43, [22, 21]) in fit_shapes
    assert ("reg", 22, None) in fit_shapes
    assert ("rank", 22, [22]) in fit_shapes
