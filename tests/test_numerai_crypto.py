"""Unit tests for the 0-NMR Numerai Crypto (tournament=12) daily pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from hl_quant.apps.numerai_crypto import (
    NumeraiCryptoClient,
    NumeraiCryptoConfig,
    apply_hl_overlay,
    run_daily_numerai_crypto,
    validate_numerai_crypto_df,
)


def _make_synthetic_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    symbols = [f"COIN{i}" for i in range(30)]
    dates = pd.date_range("2026-06-01", periods=50, freq="D")
    feat_names = [
        "feature_bollinger_20d",
        "feature_bollinger_60d",
        "feature_close_avg_20d",
        "feature_close_avg_60d",
        "feature_market_cap_avg_20d",
        "feature_market_cap_avg_60d",
        "feature_momentum_20d",
        "feature_momentum_60d",
        "feature_relative_strength_index_20d",
        "feature_relative_strength_index_60d",
        "feature_sharpe_ratio_20d",
        "feature_sharpe_ratio_60d",
        "feature_volatility_20d",
        "feature_volatility_60d",
        "feature_volume_avg_20d",
        "feature_volume_avg_60d",
    ]
    rows = []
    for dt in dates:
        for sym in symbols:
            rec: dict[str, Any] = {"symbol": sym, "date": dt}
            for fn in feat_names:
                rec[fn] = float(rng.uniform(0.0, 1.0))
            rec["target_binned_return_20"] = float(rng.choice([0.0, 0.25, 0.5, 0.75, 1.0]))
            rec["target_binned_return_60"] = float(rng.choice([0.0, 0.25, 0.5, 0.75, 1.0]))
            rows.append(rec)
    train_df = pd.DataFrame(rows).set_index("symbol")

    live_rows = []
    live_dt = pd.Timestamp("2026-07-26")
    for sym in symbols:
        rec = {"symbol": sym, "date": live_dt}
        for fn in feat_names:
            rec[fn] = float(rng.uniform(0.0, 1.0))
        live_rows.append(rec)
    live_df = pd.DataFrame(live_rows).set_index("symbol")

    from hl_quant.apps.crowdcent.features import HYPERCORE_FEATURE_COLS

    hl_rows = []
    hl_syms = symbols[:12]
    for dt in list(dates) + [live_dt]:
        for sym in hl_syms:
            rec = {"symbol": sym, "date": dt}
            for col in HYPERCORE_FEATURE_COLS:
                rec[col] = float(rng.normal())
            hl_rows.append(rec)
    hl_panel = pd.DataFrame(hl_rows)
    return train_df, live_df, hl_panel


def test_validate_numerai_crypto_df_rejects_bad_inputs_and_accepts_valid() -> None:
    good = pd.DataFrame({"symbol": ["BTC", "ETH", "SOL"], "prediction": [0.2, 0.5, 0.8]})
    validate_numerai_crypto_df(good, ["BTC", "ETH", "SOL"])

    with pytest.raises(ValueError, match="columns"):
        validate_numerai_crypto_df(good.rename(columns={"prediction": "pred"}), ["BTC", "ETH", "SOL"])
    with pytest.raises(ValueError, match="mismatch"):
        validate_numerai_crypto_df(good, ["BTC", "ETH"])
    with pytest.raises(ValueError, match="NaN"):
        bad_nan = good.copy()
        bad_nan.loc[0, "prediction"] = np.nan
        validate_numerai_crypto_df(bad_nan, ["BTC", "ETH", "SOL"])
    with pytest.raises(ValueError, match="strictly inside"):
        bad_bounds = pd.DataFrame({"symbol": ["BTC", "ETH", "SOL"], "prediction": [0.0, 0.5, 0.8]})
        validate_numerai_crypto_df(bad_bounds, ["BTC", "ETH", "SOL"])
    with pytest.raises(ValueError, match="near-constant"):
        bad_flat = pd.DataFrame({"symbol": ["BTC", "ETH", "SOL"], "prediction": [0.5, 0.5, 0.5]})
        validate_numerai_crypto_df(bad_flat, ["BTC", "ETH", "SOL"])


def test_apply_hl_overlay_preserves_non_hl_and_hl_quantiles() -> None:
    base = np.array([0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95])
    hl_scores = np.array([0.99, 0.80, 0.60, 0.40, 0.20, 0.01, 0.50, 0.50, 0.50, 0.50])
    mask = np.array([True, True, True, True, True, True, False, False, False, False])

    out = apply_hl_overlay(base, hl_scores, mask, weight=0.60)
    np.testing.assert_allclose(out[~mask], base[~mask])
    np.testing.assert_allclose(np.sort(out[mask]), np.sort(base[mask]))
    assert out[0] > base[0]
    assert out[5] < base[5]


def test_numerai_crypto_client_upload_flow_and_no_secret_leak(tmp_path: Path) -> None:
    secret = "TEST_PUBLIC$TEST_SECRET_VALUE"
    csv_path = tmp_path / "submission_exploit3_hl_macro.csv"
    csv_path.write_text("symbol,prediction\nBTC,0.6\nETH,0.4\n", encoding="utf-8")
    seen_methods: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_methods.append(f"{req.method} {req.url}")
        if req.url.host == "uploads.example.com":
            assert req.method == "PUT"
            assert "Authorization" not in req.headers
            assert secret not in str(req.url)
            return httpx.Response(200)
        assert req.headers.get("Authorization") == f"Token {secret}"
        body = json.loads(req.content.decode("utf-8"))
        q = body["query"]
        if "submissionUploadSignalsAuth" in q:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "submissionUploadSignalsAuth": {
                            "filename": "remote_sub.csv",
                            "url": "https://uploads.example.com/put?sig=ok",
                        }
                    }
                },
            )
        if "createSignalsSubmission" in q:
            return httpx.Response(
                200,
                json={"data": {"createSignalsSubmission": {"id": "sub-123", "filename": "remote_sub.csv"}}},
            )
        raise AssertionError(f"Unexpected query: {q}")

    http = httpx.Client(transport=httpx.MockTransport(handler))
    with NumeraiCryptoClient(api_token=secret, http_client=http) as client:
        receipt = client.submit_predictions(csv_path, model_id="model-uuid-1")

    assert receipt == {
        "id": "sub-123",
        "filename": "remote_sub.csv",
        "model_id": "model-uuid-1",
        "tournament": 12,
    }
    assert any(m.startswith("PUT https://uploads.example.com/") for m in seen_methods)


def test_run_daily_numerai_crypto_predict_only_and_idempotent_submit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hl_quant.apps.numerai_crypto import pipeline

    train_df, live_df, hl_panel = _make_synthetic_frames()
    cache_dir = tmp_path / "nc"
    cache_dir.mkdir(parents=True)
    train_df.to_parquet(cache_dir / "train.parquet")
    live_df.to_parquet(cache_dir / "live.parquet")

    submitted: list[tuple[str, str]] = []

    class _FakeClient:
        def get_current_round(self) -> dict[str, Any]:
            return {"number": 1429}

        def download_dataset(self, _name: str, dest: Path) -> Path:
            if dest.name == "live.parquet":
                live_df.to_parquet(dest)
            else:
                train_df.to_parquet(dest)
            return dest

        def list_crypto_models(self) -> list[dict[str, Any]]:
            return [
                {"id": "id-macro", "name": "exploit3_hl_macro", "tournament": 12},
                {"id": "id-macro-hc", "name": "exploit3_hl_macro_hc", "tournament": 12},
                {"id": "id-metaresid", "name": "exploit3_hl_mresid", "tournament": 12},
            ]

        def submit_predictions(self, csv_path: Path, *, model_id: str) -> dict[str, Any]:
            submitted.append((model_id, csv_path.name))
            return {"id": f"sub-{model_id}", "filename": csv_path.name, "model_id": model_id, "tournament": 12}

        def close(self) -> None:
            pass

    meta_hist_rows = train_df.reset_index()[["symbol", "date"]].copy()
    rng_m = np.random.default_rng(19)
    meta_hist_rows["prediction"] = rng_m.uniform(0.05, 0.95, size=len(meta_hist_rows))
    meta_hist_rows.to_parquet(cache_dir / "historical_meta_models.parquet", index=False)

    monkeypatch.setattr(pipeline, "refresh_macro_caches", lambda: {})
    monkeypatch.setattr(pipeline, "build_macro_regime_panel", lambda **_kw: pd.DataFrame())
    monkeypatch.setattr(pipeline, "_load_or_refresh_hl_panel", lambda *_a, **_kw: hl_panel)

    cfg = NumeraiCryptoConfig(cache_dir=cache_dir, hgb_max_iter=10, hgb_min_samples_leaf=10)
    pred_res = run_daily_numerai_crypto(cfg, submit=False, client=_FakeClient())  # type: ignore[arg-type]
    assert pred_res["skipped"] is False
    assert pred_res["used_hypercore"] is True
    assert pred_res["used_meta_residual"] is True
    assert pred_res["hl_live_overlap"] == 12
    assert submitted == []

    sub_res = run_daily_numerai_crypto(cfg, submit=True, client=_FakeClient())  # type: ignore[arg-type]
    assert sub_res["skipped"] is False
    assert sorted(submitted) == [
        ("id-macro", "submission_exploit3_hl_macro.csv"),
        ("id-macro-hc", "submission_exploit3_hl_macro_hc.csv"),
        ("id-metaresid", "submission_exploit3_hl_mresid.csv"),
    ]

    skip_res = run_daily_numerai_crypto(cfg, submit=True, client=_FakeClient())  # type: ignore[arg-type]
    assert skip_res["skipped"] is True
    assert skip_res["round_number"] == 1429
    assert len(submitted) == 3


def test_hypercore_overlay_includes_coins_missing_first_feature_and_bootstraps_empty_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hl_quant.apps.crowdcent.features import HYPERCORE_FEATURE_COLS
    from hl_quant.apps.numerai_crypto import pipeline

    train_df, live_df, hl_panel = _make_synthetic_frames()
    # Simulate BTC: first HyperCore column (hl_nfrc_30d) is NaN while other features are populated.
    first_col = HYPERCORE_FEATURE_COLS[0]
    hl_panel = hl_panel.copy()
    hl_panel.loc[hl_panel["symbol"] == "COIN0", first_col] = np.nan

    res = pipeline.train_and_predict_numerai_crypto(
        NumeraiCryptoConfig(cache_dir=tmp_path / "nc", hgb_max_iter=10, hgb_min_samples_leaf=10),
        train_df=train_df,
        live_df=live_df,
        hl_panel=hl_panel,
    )
    assert res["used_hypercore"] is True
    assert res["hl_live_overlap"] == 12

    fetched_coins: list[str] = []
    tail_flags: list[bool] = []

    def fake_fetch(coins: list[str], **kw: Any) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
        fetched_coins.extend(coins)
        tail_flags.append(bool(kw.get("tail_only", False)))
        return {}, {}

    monkeypatch.setattr(pipeline, "fetch_hypercore_universe_panel", fake_fetch)
    cfg_empty = NumeraiCryptoConfig(cache_dir=tmp_path / "nc2", crowdcent_cache_dir=tmp_path / "missing_cc")
    assert (
        pipeline._load_or_refresh_hl_panel(
            cfg_empty,
            ["BTC", "ETH"],
            [pd.Timestamp("2026-12-20")],
            pd.Timestamp("2026-12-25"),
            refresh_hypercore=True,
        )
        is None
    )
    assert fetched_coins == ["BTC", "ETH"]
    assert tail_flags == [False]

    fetched_coins.clear()
    tail_flags.clear()
    seeded_cc = tmp_path / "seeded_cc"
    (seeded_cc / "hypercore" / "candles").mkdir(parents=True)
    pd.DataFrame(columns=["open_ms", "close_ms", "open", "high", "low", "close", "volume"]).to_parquet(
        seeded_cc / "hypercore" / "candles" / "BTC.parquet", index=False
    )
    cfg_seeded = NumeraiCryptoConfig(cache_dir=tmp_path / "nc3", crowdcent_cache_dir=seeded_cc)
    assert (
        pipeline._load_or_refresh_hl_panel(
            cfg_seeded,
            ["BTC", "ETH"],
            [pd.Timestamp("2026-12-20")],
            pd.Timestamp("2026-12-25"),
            refresh_hypercore=True,
        )
        is None
    )
    assert fetched_coins == ["BTC"]
    assert tail_flags == [True]

    fetched_coins.clear()
    assert (
        pipeline._load_or_refresh_hl_panel(
            cfg_empty,
            ["BTC", "ETH"],
            [pd.Timestamp("2026-12-20")],
            pd.Timestamp("2026-12-25"),
            refresh_hypercore=False,
        )
        is None
    )
    assert fetched_coins == []


def test_numerai_crypto_client_uses_retry_transport_and_20h_ttl() -> None:
    from hl_quant.apps.numerai_crypto import pipeline
    from hl_quant.common.http import RetryingHTTPTransport

    assert pipeline._CACHE_TTL_S == 72_000.0
    cli = NumeraiCryptoClient(api_token="pub$sec")
    try:
        assert isinstance(cli._http._transport, RetryingHTTPTransport)
        assert cli._http._transport.policy.max_retries == 2
    finally:
        cli.close()


def test_meta_hist_download_failure_falls_back_to_stale_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os
    import time

    from hl_quant.apps.numerai_crypto import pipeline
    from hl_quant.common.degradation import degradation_counts, reset_degradations

    train_df, live_df, hl_panel = _make_synthetic_frames()
    cache_dir = tmp_path / "nc_stale_meta"
    cache_dir.mkdir(parents=True)
    train_df.to_parquet(cache_dir / "train.parquet")
    live_df.to_parquet(cache_dir / "live.parquet")

    meta_hist_path = cache_dir / "historical_meta_models.parquet"
    tr_reset = train_df.reset_index()
    rng_m = np.random.default_rng(13)
    meta_hist_rows = tr_reset[["symbol", "date"]].copy()
    meta_hist_rows["prediction"] = rng_m.uniform(0.05, 0.95, size=len(meta_hist_rows))
    meta_hist_rows.to_parquet(meta_hist_path, index=False)
    old_ts = time.time() - 75_000.0  # > 20h TTL
    os.utime(meta_hist_path, (old_ts, old_ts))

    class _FailingMetaClient:
        def get_current_round(self) -> dict[str, Any]:
            return {"number": 1430}

        def download_dataset(self, filename: str, dest: Path) -> Path:
            if filename == "crypto/v2.0/historical_meta_models.parquet":
                raise RuntimeError("transient 503 on meta_hist")
            if filename == "crypto/v2.0/live.parquet":
                live_df.to_parquet(dest)
            return dest

        def close(self) -> None:
            pass

    monkeypatch.setattr(pipeline, "refresh_macro_caches", lambda: {})
    monkeypatch.setattr(pipeline, "build_macro_regime_panel", lambda **_kw: pd.DataFrame())
    monkeypatch.setattr(pipeline, "_load_or_refresh_hl_panel", lambda *_a, **_kw: hl_panel)

    reset_degradations()
    cfg = NumeraiCryptoConfig(cache_dir=cache_dir, hgb_max_iter=10, hgb_min_samples_leaf=10)
    res = run_daily_numerai_crypto(cfg, submit=False, client=_FailingMetaClient())  # type: ignore[arg-type]
    assert res["skipped"] is False
    assert res["used_meta_residual"] is True
    assert any(
        op == "refresh_meta_hist_for_numerai_crypto" for (_mod, op) in degradation_counts()
    )
