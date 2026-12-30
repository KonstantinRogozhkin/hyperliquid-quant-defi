"""Offline regression tests for the isolated Allora Forge 15m Volatility worker package."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hl_quant.apps.allora import (
    DEFAULT_VOL_TOPICS,
    MICRO_COLUMNS,
    AlloraVolConfig,
    HybridVolModel,
    build_microstructure_features,
    build_spot_vol_features,
    compute_vol_metrics,
    compute_volatility_target,
    load_allora_status,
    predict_topic_once,
    resolve_topic_specs,
    run_allora_vol_workers,
    train_topic_model,
)
from hl_quant.apps.allora import worker as worker_mod


def _make_synthetic_spot_1m(n: int = 2400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start_ms = 1_795_000_020_000  # aligned to minute
    open_ms = start_ms + np.arange(n, dtype=np.int64) * 60_000
    # Heteroskedastic log-returns so volatility forecasting has real signal.
    vol = np.full(n, 0.001, dtype=np.float64)
    for i in range(1, n):
        vol[i] = np.clip(0.92 * vol[i - 1] + 0.00015 + abs(rng.normal(0, 0.00018)), 0.0003, 0.01)
    rets = rng.normal(0.0, vol)
    close = 50_000.0 * np.exp(np.cumsum(rets))
    open_px = np.concatenate([[50_000.0], close[:-1]])
    spread = np.abs(rng.normal(0.0, vol * 0.5)) * close
    high = np.maximum(open_px, close) + spread
    low = np.clip(np.minimum(open_px, close) - spread, 1.0, None)
    volume = rng.lognormal(mean=2.0, sigma=0.5, size=n)
    return pd.DataFrame(
        {"open_ms": open_ms, "open": open_px, "high": high, "low": low, "close": close, "volume": volume}
    )


def _make_synthetic_5m(spot_df: pd.DataFrame, seed: int = 11) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx_5m = np.arange(0, len(spot_df), 5)
    open_ms = spot_df["open_ms"].to_numpy(dtype=np.int64)[idx_5m]
    close_s = spot_df["close"].to_numpy(dtype=np.float64)[idx_5m]
    perp_5m = pd.DataFrame(
        {
            "open_ms": open_ms,
            "open": close_s,
            "high": close_s * 1.001,
            "low": close_s * 0.999,
            "close": close_s * (1.0 + rng.normal(0.0, 0.0004, len(open_ms))),
            "volume": rng.lognormal(mean=3.5, sigma=0.4, size=len(open_ms)),
        }
    )
    oi_5m = pd.DataFrame(
        {
            "open_ms": open_ms,
            "open_interest": 100_000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.003, len(open_ms)))),
        }
    )
    taker_5m = pd.DataFrame(
        {
            "open_ms": open_ms,
            "taker_imbalance": np.clip(rng.normal(0.0, 0.25, len(open_ms)), -1.0, 1.0),
        }
    )
    return perp_5m, oi_5m, taker_5m


def test_topic_catalog_and_config_env_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    by_asset = {s.asset: s for s in DEFAULT_VOL_TOPICS}
    assert {a: s.testnet_topic_id for a, s in by_asset.items()} == {"BTC": 79, "ETH": 80, "XRP": 81, "SOL": 82}
    assert {a: s.mainnet_topic_id for a, s in by_asset.items()} == {"BTC": 20, "ETH": 21, "XRP": 22, "SOL": 23}

    monkeypatch.setenv("HL_ALLORA_NETWORK", "testnet")
    monkeypatch.setenv("HL_ALLORA_CACHE_DIR", str(tmp_path / "allora_cache"))
    cfg = AlloraVolConfig.from_env()
    assert cfg.network == "testnet"
    assert cfg.cache_dir == tmp_path / "allora_cache"
    assert len(resolve_topic_specs(["btc", "SOL"])) == 2

    with pytest.raises(ValueError, match="Unsupported Allora network"):
        AlloraVolConfig(network="devnet")
    with pytest.raises(ValueError, match="No matching Allora"):
        resolve_topic_specs(["DOGE"])


def test_volatility_target_exact_sqrt15_formula() -> None:
    spot = _make_synthetic_spot_1m(n=80, seed=3)
    target = compute_volatility_target(spot["close"], horizon_bars=15)
    assert target.iloc[-15:].isna().all()
    t = 20
    log_rets = np.log(spot["close"].to_numpy(dtype=np.float64)[t : t + 16])
    expected = float(np.std(np.diff(log_rets), ddof=1) * math.sqrt(15.0))
    assert target.iloc[t] == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_spot_and_micro_features_strict_causality() -> None:
    spot = _make_synthetic_spot_1m(n=1800, seed=5)
    perp_5m, oi_5m, taker_5m = _make_synthetic_5m(spot, seed=9)
    t = 1600
    t_ms = int(spot["open_ms"].iloc[t])

    base_s = build_spot_vol_features(spot)
    base_m = build_microstructure_features(spot, perp_5m=perp_5m, oi_5m=oi_5m, taker_5m=taker_5m)

    spot_p = spot.copy()
    spot_p.loc[spot_p.index > t, ["open", "high", "low", "close"]] *= 3.0
    spot_p.loc[spot_p.index > t, "volume"] *= 10.0

    # Perturb every 5m bar that is NOT yet completed at t (avail_ms = open_ms + 300_000 > t_ms).
    perp_p = perp_5m.copy()
    perp_p.loc[perp_p["open_ms"] + 300_000 > t_ms, ["close", "volume"]] *= 5.0
    oi_p = oi_5m.copy()
    oi_p.loc[oi_p["open_ms"] + 300_000 > t_ms, "open_interest"] *= 4.0
    taker_p = taker_5m.copy()
    taker_p.loc[taker_p["open_ms"] + 300_000 > t_ms, "taker_imbalance"] = 0.99

    pert_s = build_spot_vol_features(spot_p)
    pert_m = build_microstructure_features(spot_p, perp_5m=perp_p, oi_5m=oi_p, taker_5m=taker_p)

    pd.testing.assert_series_equal(base_s.iloc[t], pert_s.iloc[t], check_exact=True)
    pd.testing.assert_series_equal(base_m.iloc[t], pert_m.iloc[t], check_exact=True)


def test_microstructure_graceful_degradation_when_missing() -> None:
    spot = _make_synthetic_spot_1m(n=300, seed=13)
    micro = build_microstructure_features(spot, perp_5m=None, oi_5m=None, taker_5m=None)
    assert list(micro.columns) == list(MICRO_COLUMNS)
    assert len(micro) == len(spot)
    assert not micro.isna().any().any()
    assert (micro.to_numpy(dtype=np.float64) == 0.0).all()


def test_hybrid_vol_model_fit_predict_bounds_and_persistence(tmp_path: Path) -> None:
    spot = _make_synthetic_spot_1m(n=2600, seed=17)
    perp_5m, oi_5m, taker_5m = _make_synthetic_5m(spot, seed=19)
    sf = build_spot_vol_features(spot)
    mf = build_microstructure_features(spot, perp_5m=perp_5m, oi_5m=oi_5m, taker_5m=taker_5m)
    y = compute_volatility_target(spot["close"], horizon_bars=15)

    idx = np.arange(0, len(spot), 5)
    Xs = sf.iloc[idx].to_numpy(dtype=np.float64)
    Xm = mf.iloc[idx].to_numpy(dtype=np.float64)
    yv = y.iloc[idx].to_numpy(dtype=np.float64)
    valid = np.isfinite(yv) & (yv > 0.0) & np.all(np.isfinite(Xs), axis=1) & np.all(np.isfinite(Xm), axis=1)
    Xs, Xm, yv = Xs[valid], Xm[valid], yv[valid]

    model = HybridVolModel(spot_cols=list(sf.columns), micro_cols=list(mf.columns)).fit(Xs, Xm, yv)
    preds = model.predict(Xs, Xm)
    assert np.all(np.isfinite(preds))
    assert np.all(preds >= model.floor_)
    assert np.all(preds <= model.cap_)

    metrics = compute_vol_metrics(yv, preds)
    assert metrics["qlike"] >= 0.0
    assert math.isfinite(metrics["r2"])
    assert math.isfinite(metrics["composite_score"])

    pkl_path = tmp_path / "BTC_15M_VOL.pkl"
    model.save(pkl_path)
    loaded = HybridVolModel.load(pkl_path)
    np.testing.assert_allclose(preds, loaded.predict(Xs, Xm), rtol=0.0, atol=0.0)


def test_train_and_predict_once_end_to_end_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spot = _make_synthetic_spot_1m(n=3000, seed=23)
    perp_5m, oi_5m, taker_5m = _make_synthetic_5m(spot, seed=29)
    monkeypatch.setattr(worker_mod, "fetch_binance_spot_1m", lambda *a, **kw: spot)
    monkeypatch.setattr(worker_mod, "fetch_binance_futures_5m_bundle", lambda *a, **kw: (perp_5m, oi_5m, taker_5m))
    monkeypatch.setattr(worker_mod, "fetch_deribit_dvol_daily", lambda *a, **kw: pd.Series(dtype=np.float64))
    monkeypatch.setattr(worker_mod, "fetch_binance_funding_series", lambda *a, **kw: pd.Series(dtype=np.float64))
    monkeypatch.delenv("ALLORA_API_KEY", raising=False)

    cfg = AlloraVolConfig(network="testnet", cache_dir=tmp_path / "hl_allora")
    spec = resolve_topic_specs(["BTC"])[0]

    meta = train_topic_model(spec, cfg, refresh_data=True)
    assert meta["topic_id"] == 79
    assert meta["has_perp_5m"] is True and meta["has_oi_5m"] is True and meta["has_taker_5m"] is True
    assert (cfg.cache_dir / "models" / "BTC_15M_VOL.pkl").is_file()
    assert (cfg.cache_dir / "models" / "BTC_15M_VOL.json").is_file()

    pred = predict_topic_once(spec, cfg, refresh_data=True, auto_train=False)
    assert pred["topic_id"] == 79
    assert pred["pred_15m_vol"] > 0.0
    assert (cfg.cache_dir / "state.json").is_file()

    dry = run_allora_vol_workers((spec,), cfg, dry_run=True)
    assert dry["mode"] == "dry_run"
    assert len(dry["predictions"]) == 1

    st = load_allora_status(cfg, (spec,))
    assert st["has_api_key"] is False
    assert st["topics"][0]["model_ready"] is True
    assert st["topics"][0]["latest_prediction"]["pred_15m_vol"] > 0.0


def test_fetch_spot_drops_forming_bar_and_preserves_training_cache(tmp_path: Path) -> None:
    import httpx
    from hl_quant.apps.allora.data_feed import MS_PER_DAY, MS_PER_MINUTE, fetch_binance_spot_1m

    now_ms = 1_798_569_150_000  # 30s into a minute
    old_ms = now_ms - 5 * MS_PER_DAY
    old_df = pd.DataFrame(
        [{"open_ms": old_ms, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 10.0}]
    )
    cache_path = tmp_path / "BTCUSDT_spot_1m.parquet"
    old_df.to_parquet(cache_path, index=False)

    completed_ms = (now_ms // MS_PER_MINUTE) * MS_PER_MINUTE - MS_PER_MINUTE
    forming_ms = (now_ms // MS_PER_MINUTE) * MS_PER_MINUTE

    def _handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[
                [completed_ms, "100", "102", "99", "101", "5", completed_ms + 59_999],
                [forming_ms, "101", "110", "101", "109", "99", forming_ms + 59_999],
            ],
        )

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        ret = fetch_binance_spot_1m(
            "BTCUSDT",
            cache_path=cache_path,
            lookback_days=2,
            retain_days=45,
            client=client,
            now_ms=now_ms,
        )
    assert list(ret["open_ms"]) == [completed_ms]
    saved = pd.read_parquet(cache_path)
    assert set(saved["open_ms"]) == {old_ms, completed_ms}
    assert forming_ms not in set(saved["open_ms"])


def test_concurrent_update_state_preserves_all_topics(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    cfg = AlloraVolConfig(network="testnet", cache_dir=tmp_path / "hl_allora")
    specs = resolve_topic_specs(["BTC", "ETH", "XRP", "SOL"])

    def _write(spec: object) -> None:
        from hl_quant.apps.allora.config import AlloraTopicSpec

        assert isinstance(spec, AlloraTopicSpec)
        worker_mod._update_state(cfg, spec, {"topic_id": spec.testnet_topic_id, "pred_15m_vol": 0.002})

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_write, specs))
    st = load_allora_status(cfg, specs)
    assert all(row["latest_prediction"] is not None for row in st["topics"])


def test_wallet_path_headless_creation_and_submission_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import stat
    import sys
    import types

    wallet_dir = tmp_path / "worker_secrets"
    cfg_test = AlloraVolConfig(network="testnet", cache_dir=tmp_path / "hl_allora", wallet_dir=wallet_dir)
    cfg_main = AlloraVolConfig(network="mainnet", cache_dir=tmp_path / "hl_allora", wallet_dir=wallet_dir)
    assert cfg_test.wallet_path == wallet_dir / "wallet_testnet.mnemonic"
    assert cfg_main.wallet_path == wallet_dir / "wallet_mainnet.mnemonic"
    assert cfg_test.wallet_path.parent != cfg_test.cache_dir

    calls = {"generated": 0}

    class _FakeWallet:
        def __init__(self, address: str) -> None:
            self._address = address

        def address(self) -> str:
            return self._address

    class _FakeLocalWallet:
        @staticmethod
        def from_mnemonic(mnemonic: str, prefix: str) -> _FakeWallet:
            assert prefix == "allo"
            return _FakeWallet(f"allo1stub{len(mnemonic.split())}")

    def _fake_generate_mnemonic() -> str:
        calls["generated"] += 1
        return f"alpha beta gamma delta epsilon zeta eta theta iota kappa lambda word{calls['generated']}"

    cosmpy_mod = types.ModuleType("cosmpy")
    aerial_mod = types.ModuleType("cosmpy.aerial")
    wallet_mod = types.ModuleType("cosmpy.aerial.wallet")
    mnemonic_mod = types.ModuleType("cosmpy.mnemonic")
    wallet_mod.LocalWallet = _FakeLocalWallet  # type: ignore[attr-defined]
    mnemonic_mod.generate_mnemonic = _fake_generate_mnemonic  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cosmpy", cosmpy_mod)
    monkeypatch.setitem(sys.modules, "cosmpy.aerial", aerial_mod)
    monkeypatch.setitem(sys.modules, "cosmpy.aerial.wallet", wallet_mod)
    monkeypatch.setitem(sys.modules, "cosmpy.mnemonic", mnemonic_mod)

    wallet_path, addr1 = worker_mod._ensure_worker_wallet(cfg_test)
    assert wallet_path == cfg_test.wallet_path
    assert wallet_path.is_file()
    assert stat.S_IMODE(wallet_path.stat().st_mode) == 0o600
    assert calls["generated"] == 1
    assert addr1 == "allo1stub12"
    first_mnemonic = wallet_path.read_text(encoding="utf-8")

    # Second call reuses existing mnemonic idempotently.
    wallet_path2, addr2 = worker_mod._ensure_worker_wallet(cfg_test)
    assert wallet_path2 == wallet_path
    assert addr2 == addr1
    assert calls["generated"] == 1
    assert wallet_path2.read_text(encoding="utf-8") == first_mnemonic

    spec = resolve_topic_specs(["BTC"])[0]
    worker_mod._update_state(cfg_test, spec, {"topic_id": 79, "pred_15m_vol": 0.0025})
    worker_mod._record_submission(cfg_test, spec, tx_hash="0xabc123", nonce=42)
    # Intervening prediction update must preserve submission telemetry fields.
    worker_mod._update_state(cfg_test, spec, {"topic_id": 79, "pred_15m_vol": 0.0031})
    worker_mod._record_submission(cfg_test, spec, tx_hash="0xdef456", nonce=43)

    st = load_allora_status(cfg_test, (spec,))
    assert st["wallet_ready"] is True
    assert st["worker_address"] == addr1
    pred_state = st["topics"][0]["latest_prediction"]
    assert pred_state["pred_15m_vol"] == 0.0031
    assert pred_state["last_tx_hash"] == "0xdef456"
    assert pred_state["last_nonce"] == 43
    assert pred_state["submissions_count"] == 2


def test_sdk_topic_worker_isolates_transient_tx_error_and_uses_priority_fee(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import sys
    import types

    class _FakeFeeTier:
        STANDARD = "standard"
        PRIORITY = "priority"

    class _FakeTxError(Exception):
        pass

    captured_kwargs: list[dict[str, object]] = []
    run_calls = {"count": 0}

    class _FakeWorkerInstance:
        async def run(self):  # type: ignore[no-untyped-def]
            run_calls["count"] += 1
            if run_calls["count"] == 1:
                raise _FakeTxError("mempool full")
            yield types.SimpleNamespace(
                submission=0.002,
                tx_result=types.SimpleNamespace(txhash="AABBCC777", height=12345),
            )

    class _FakeAlloraWorker:
        @staticmethod
        def inferer(**kwargs: object) -> _FakeWorkerInstance:
            captured_kwargs.append(dict(kwargs))
            return _FakeWorkerInstance()

    class _FakeNetworkConfig:
        @staticmethod
        def testnet(**kwargs: object) -> str:
            assert kwargs.get("congestion_aware_fees") is False
            return "testnet-cfg"

        @staticmethod
        def mainnet(**kwargs: object) -> str:
            assert kwargs.get("congestion_aware_fees") is False
            return "mainnet-cfg"

    class _FakeWalletConfig:
        def __init__(self, mnemonic_file: str) -> None:
            self.mnemonic_file = mnemonic_file

    sdk_mod = types.ModuleType("allora_sdk")
    sdk_rpc_mod = types.ModuleType("allora_sdk.rpc_client")
    sdk_tx_mod = types.ModuleType("allora_sdk.rpc_client.tx_manager")
    sdk_mod.AlloraNetworkConfig = _FakeNetworkConfig  # type: ignore[attr-defined]
    sdk_mod.AlloraWalletConfig = _FakeWalletConfig  # type: ignore[attr-defined]
    sdk_mod.AlloraWorker = _FakeAlloraWorker  # type: ignore[attr-defined]
    sdk_tx_mod.FeeTier = _FakeFeeTier  # type: ignore[attr-defined]
    sdk_tx_mod.TxError = _FakeTxError  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "allora_sdk", sdk_mod)
    monkeypatch.setitem(sys.modules, "allora_sdk.rpc_client", sdk_rpc_mod)
    monkeypatch.setitem(sys.modules, "allora_sdk.rpc_client.tx_manager", sdk_tx_mod)

    cfg = AlloraVolConfig(network="testnet", cache_dir=tmp_path / "hl_allora", wallet_dir=tmp_path / "secrets")
    spec = resolve_topic_specs(["BTC"])[0]
    wallet_path = tmp_path / "secrets" / "wallet_testnet.mnemonic"
    lock = asyncio.Lock()

    asyncio.run(
        worker_mod._run_sdk_topic_worker(
            spec,
            cfg,
            wallet_path=wallet_path,
            api_key="forge_test_key",
            submission_lock=lock,
            show_banner=True,
            start_delay_s=0.0,
            retry_delay_s=0.0,
            max_retries=2,
        )
    )

    assert run_calls["count"] == 2
    assert len(captured_kwargs) == 2
    assert captured_kwargs[0]["fee_tier"] == _FakeFeeTier.PRIORITY
    assert captured_kwargs[0]["polling_interval"] == cfg.polling_interval_secs == 10
    assert captured_kwargs[0]["api_key"] == "forge_test_key"
    assert captured_kwargs[0]["lock"] is lock
    assert isinstance(captured_kwargs[0]["wallet"], _FakeWalletConfig)
    assert captured_kwargs[0]["wallet"].mnemonic_file == str(wallet_path)
    assert captured_kwargs[0]["show_banner"] is True
    assert captured_kwargs[1]["show_banner"] is False

    st = load_allora_status(cfg, (spec,))
    pred_state = st["topics"][0]["latest_prediction"]
    assert pred_state["last_tx_hash"] == "AABBCC777"
    assert pred_state["last_nonce"] == 12345
    assert pred_state["submissions_count"] == 1


def test_per_topic_wallets_isolation_and_idempotency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import stat
    import sys
    import types

    wallet_dir = tmp_path / "secrets"
    cfg = AlloraVolConfig(network="testnet", cache_dir=tmp_path / "hl_allora", wallet_dir=wallet_dir)
    specs = resolve_topic_specs(["BTC", "ETH", "XRP", "SOL"])
    by_asset = {s.asset: s for s in specs}

    assert cfg.topic_wallet_path(by_asset["BTC"]) == wallet_dir / "wallet_testnet.mnemonic"
    assert cfg.topic_wallet_path(by_asset["ETH"]) == wallet_dir / "wallet_testnet_eth.mnemonic"
    assert cfg.topic_wallet_path(by_asset["XRP"]) == wallet_dir / "wallet_testnet_xrp.mnemonic"
    assert cfg.topic_wallet_path(by_asset["SOL"]) == wallet_dir / "wallet_testnet_sol.mnemonic"

    seq = {"n": 0}

    class _FakeWallet:
        def __init__(self, addr: str) -> None:
            self._addr = addr

        def address(self) -> str:
            return self._addr

    class _FakeLocalWallet:
        @staticmethod
        def from_mnemonic(mnemonic: str, prefix: str) -> _FakeWallet:
            assert prefix == "allo"
            tag = mnemonic.split()[-1]
            return _FakeWallet(f"allo1topic{tag}")

    def _fake_generate_mnemonic() -> str:
        seq["n"] += 1
        return f"a b c d e f g h i j k w{seq['n']}"

    cosmpy_mod = types.ModuleType("cosmpy")
    aerial_mod = types.ModuleType("cosmpy.aerial")
    wallet_mod = types.ModuleType("cosmpy.aerial.wallet")
    mnemonic_mod = types.ModuleType("cosmpy.mnemonic")
    wallet_mod.LocalWallet = _FakeLocalWallet  # type: ignore[attr-defined]
    mnemonic_mod.generate_mnemonic = _fake_generate_mnemonic  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cosmpy", cosmpy_mod)
    monkeypatch.setitem(sys.modules, "cosmpy.aerial", aerial_mod)
    monkeypatch.setitem(sys.modules, "cosmpy.aerial.wallet", wallet_mod)
    monkeypatch.setitem(sys.modules, "cosmpy.mnemonic", mnemonic_mod)

    first = worker_mod._ensure_topic_wallets(cfg, specs)
    assert seq["n"] == 4
    addrs = {addr for _p, addr in first.values()}
    assert len(addrs) == 4
    for path, _addr in first.values():
        assert stat.S_IMODE(path.stat().st_mode) == 0o600

    # Idempotent on second call.
    second = worker_mod._ensure_topic_wallets(cfg, specs)
    assert seq["n"] == 4
    assert second == first

    st = load_allora_status(cfg, specs)
    assert st["worker_address"] == first["BTC_15M_VOL"][1]
    assert len(st["worker_addresses"]) == 4
    assert st["worker_addresses"]["ETH_15M_VOL"] == first["ETH_15M_VOL"][1]


def test_btc_spillover_strict_causality_and_backend_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util
    from hl_quant.apps.allora import BTC_SPILLOVER_COLUMNS, build_btc_spillover_features

    by_asset = {s.asset: s for s in DEFAULT_VOL_TOPICS}
    assert by_asset["BTC"].use_btc_spillover is False
    assert by_asset["SOL"].use_btc_spillover is True
    assert by_asset["ETH"].use_btc_spillover is True
    assert by_asset["XRP"].use_btc_spillover is True

    spot = _make_synthetic_spot_1m(n=1800, seed=31)
    btc = _make_synthetic_spot_1m(n=1800, seed=37)
    empty_sp = build_btc_spillover_features(spot, None)
    assert list(empty_sp.columns) == list(BTC_SPILLOVER_COLUMNS)
    assert (empty_sp.to_numpy(dtype=np.float64) == 0.0).all()

    t = 1600
    t_ms = int(spot["open_ms"].iloc[t])
    base_sp = build_btc_spillover_features(spot, btc)
    btc_p = btc.copy()
    btc_p.loc[btc_p["open_ms"] > t_ms, ["open", "high", "low", "close"]] *= 4.0
    btc_p.loc[btc_p["open_ms"] > t_ms, "volume"] *= 12.0
    pert_sp = build_btc_spillover_features(spot, btc_p)
    pd.testing.assert_series_equal(base_sp.iloc[t], pert_sp.iloc[t], check_exact=True)

    # Verify HybridVolModel works cleanly with HGB fallback when LightGBM is unavailable.
    sf = build_spot_vol_features(spot)
    mf = build_microstructure_features(spot)
    y = compute_volatility_target(spot["close"], horizon_bars=15)
    idx = np.arange(0, len(spot), 5)
    Xs = sf.iloc[idx].to_numpy(dtype=np.float64)
    Xm = mf.iloc[idx].to_numpy(dtype=np.float64)
    yv = y.iloc[idx].to_numpy(dtype=np.float64)
    valid = np.isfinite(yv) & (yv > 0.0) & np.all(np.isfinite(Xs), axis=1) & np.all(np.isfinite(Xm), axis=1)

    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "lightgbm" else orig_find_spec(name))
    hgb_model = HybridVolModel(spot_cols=list(sf.columns), micro_cols=list(mf.columns)).fit(
        Xs[valid], Xm[valid], yv[valid]
    )
    assert hgb_model.nonlinear_backend_ == "hgb_gamma"
    preds = hgb_model.predict(Xs[valid][:10], Xm[valid][:10])
    assert np.all(np.isfinite(preds)) and np.all(preds > 0.0)


def test_btc_cache_refresh_is_serialized_and_atomic_tmp_paths_unique(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    import os
    import threading
    import time
    from hl_quant.apps.allora import data_feed as data_feed_mod

    spot = _make_synthetic_spot_1m(n=40, seed=41)
    cfg = AlloraVolConfig(network="testnet", cache_dir=tmp_path / "hl_allora")
    btc_spec = resolve_topic_specs(["BTC"])[0]

    counter_lock = threading.Lock()
    active = 0
    max_active = 0
    calls = 0

    def _fake_fetch(*_args: object, **_kwargs: object) -> pd.DataFrame:
        nonlocal active, max_active, calls
        with counter_lock:
            active += 1
            max_active = max(max_active, active)
            calls += 1
        time.sleep(0.03)
        with counter_lock:
            active -= 1
        return spot

    monkeypatch.setattr(worker_mod, "fetch_binance_spot_1m", _fake_fetch)
    monkeypatch.setattr(
        worker_mod,
        "fetch_binance_futures_5m_bundle",
        lambda *_a, **_kw: (pd.DataFrame(), pd.DataFrame(), pd.DataFrame()),
    )

    def _invoke(i: int) -> None:
        if i == 0:
            worker_mod._load_cached_data(btc_spec, cfg, refresh_data=True, spot_days=2, micro_days=2, client=None)
        else:
            worker_mod._load_btc_spot_1m(cfg, refresh_data=True, spot_days=2, client=None)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(_invoke, [0, 1, 2]))

    assert calls == 3
    assert max_active == 1

    # Verify concurrent _write_parquet_atomic calls use distinct temporary filenames.
    tmp_names: list[str] = []
    tmp_lock = threading.Lock()
    orig_replace = os.replace

    def _spy_replace(src: object, dst: object) -> None:
        with tmp_lock:
            tmp_names.append(Path(str(src)).name)
        orig_replace(str(src), str(dst))

    monkeypatch.setattr(os, "replace", _spy_replace)
    target_path = tmp_path / "shared.parquet"
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _i: data_feed_mod._write_parquet_atomic(spot, target_path), range(4)))

    assert len(tmp_names) == 4
    assert len(set(tmp_names)) == 4


def test_config_custom_node_urls_and_congestion_aware_fees(monkeypatch: pytest.MonkeyPatch) -> None:
    from hl_quant.apps.allora.config import (
        ALLORA_GRPC_URL_ENV_VAR,
        ALLORA_REST_URL_ENV_VAR,
        ALLORA_WEBSOCKET_URL_ENV_VAR,
        DEFAULT_MAINNET_REST_URL,
        DEFAULT_TESTNET_REST_URL,
    )

    monkeypatch.delenv(ALLORA_GRPC_URL_ENV_VAR, raising=False)
    monkeypatch.delenv(ALLORA_WEBSOCKET_URL_ENV_VAR, raising=False)
    monkeypatch.delenv(ALLORA_REST_URL_ENV_VAR, raising=False)

    default_cfg = AlloraVolConfig.from_env(network="testnet")
    assert default_cfg.congestion_aware_fees is False
    assert default_cfg.grpc_url is None
    assert default_cfg.websocket_url is None
    assert default_cfg.rest_url is None
    assert default_cfg.effective_rest_url == DEFAULT_TESTNET_REST_URL

    mainnet_cfg = AlloraVolConfig.from_env(network="mainnet")
    assert mainnet_cfg.effective_rest_url == DEFAULT_MAINNET_REST_URL

    monkeypatch.setenv(ALLORA_GRPC_URL_ENV_VAR, "grpc+https://custom.node:443")
    monkeypatch.setenv(ALLORA_WEBSOCKET_URL_ENV_VAR, "wss://custom.node/websocket")
    monkeypatch.setenv(ALLORA_REST_URL_ENV_VAR, "https://custom-rest.node/")
    custom_cfg = AlloraVolConfig.from_env(network="testnet")
    assert custom_cfg.grpc_url == "grpc+https://custom.node:443"
    assert custom_cfg.websocket_url == "wss://custom.node/websocket"
    assert custom_cfg.effective_rest_url == "https://custom-rest.node"

    with pytest.raises(ValueError):
        AlloraVolConfig(submit_transient_max_retries=-1)
    with pytest.raises(ValueError):
        AlloraVolConfig(submit_transient_retry_base_secs=0.0)
    with pytest.raises(ValueError):
        AlloraVolConfig(submit_transient_retry_base_secs=5.0, submit_transient_retry_max_secs=2.0)


def test_transient_submit_retry_recovers_mempool_full_and_nonce_lag(tmp_path: Path) -> None:
    import asyncio
    from types import SimpleNamespace

    from hl_quant.common.io import read_json_safe

    class _FakeTxError(Exception):
        def __init__(self, codespace: str, code: int, message: str) -> None:
            super().__init__(message)
            self.codespace = codespace
            self.code = code

    cfg = AlloraVolConfig(
        network="testnet",
        cache_dir=tmp_path / "hl_allora",
        submit_transient_max_retries=4,
        submit_transient_retry_base_secs=2.0,
        submit_transient_retry_max_secs=10.0,
    )
    spec = resolve_topic_specs(["BTC"])[0]
    outcomes: list[object] = [
        _FakeTxError("sdk", 20, "mempool is full"),
        _FakeTxError("emissions", 12, "unfulfilled nonce not found for topic 79"),
        SimpleNamespace(tx_hash="0xabc123", nonce=101),
    ]
    calls = 0
    delays: list[float] = []

    async def _fake_submit(nonce: int, account_seq: int | None = None) -> object:
        nonlocal calls
        assert nonce == 101
        assert account_seq is None
        res = outcomes[calls]
        calls += 1
        return res

    async def _fake_sleep(delay: float) -> None:
        delays.append(delay)

    fake_worker = SimpleNamespace(use_case=SimpleNamespace(submit=_fake_submit), _ctx=None)
    worker_mod._wrap_use_case_transient_retry(fake_worker, spec, cfg, sleep_fn=_fake_sleep)
    final = asyncio.run(fake_worker.use_case.submit(101, None))

    assert calls == 3
    assert delays == [2.0, 3.0]
    assert getattr(final, "tx_hash", None) == "0xabc123"

    state = read_json_safe(cfg.cache_dir / "state.json")
    assert isinstance(state, dict)
    entry = state["topics"][spec.name]
    assert entry["transient_retry_count"] == 2
    assert entry["transient_recovered_count"] == 1
    assert entry["last_transient_reason"] == "unfulfilled_nonce_lag"


def test_transient_submit_retry_stops_on_terminal_errors(tmp_path: Path) -> None:
    import asyncio
    from types import SimpleNamespace

    class AlreadySubmittedError(Exception):
        code = 13

    class TxExpiredError(Exception):
        code = 30

    class _PermError(Exception):
        codespace = "emissions"
        code = 5

    cfg = AlloraVolConfig(network="testnet", cache_dir=tmp_path / "hl_allora", submit_transient_max_retries=3)
    spec = resolve_topic_specs(["ETH"])[0]

    for err in (AlreadySubmittedError("already"), TxExpiredError("expired"), _PermError("unauthorized")):
        calls = 0
        sleeps = 0

        async def _fake_submit(_nonce: int, _seq: int | None = None, _err: Exception = err) -> object:
            nonlocal calls
            calls += 1
            return _err

        async def _fake_sleep(_delay: float) -> None:
            nonlocal sleeps
            sleeps += 1

        fake_worker = SimpleNamespace(use_case=SimpleNamespace(submit=_fake_submit), _ctx=None)
        worker_mod._wrap_use_case_transient_retry(fake_worker, spec, cfg, sleep_fn=_fake_sleep)
        res = asyncio.run(fake_worker.use_case.submit(202, None))
        assert res is err
        assert calls == 1
        assert sleeps == 0

    # A transient rejection followed by a terminal error must NOT increment transient_recovered_count.
    seq_outcomes = [_PermError("mempool is full"), TxExpiredError("expired")]
    seq_idx = 0

    async def _mempool_then_expired(_nonce: int, _seq: int | None = None) -> object:
        nonlocal seq_idx
        out = seq_outcomes[seq_idx]
        seq_idx += 1
        return out

    async def _noop_sleep(_delay: float) -> None:
        return None

    from hl_quant.common.io import read_json_safe

    seq_worker = SimpleNamespace(use_case=SimpleNamespace(submit=_mempool_then_expired), _ctx=None)
    worker_mod._wrap_use_case_transient_retry(seq_worker, spec, cfg, sleep_fn=_noop_sleep)
    res_seq = asyncio.run(seq_worker.use_case.submit(203, None))
    assert isinstance(res_seq, TxExpiredError)
    state = read_json_safe(cfg.cache_dir / "state.json")
    assert isinstance(state, dict)
    entry = state["topics"][spec.name]
    assert entry["transient_retry_count"] == 1
    assert int(entry.get("transient_recovered_count") or 0) == 0


def test_transient_submit_retry_caps_at_max_retries(tmp_path: Path) -> None:
    import asyncio
    from types import SimpleNamespace

    from hl_quant.common.io import read_json_safe

    class _MempoolFull(Exception):
        codespace = "sdk"
        code = 20

    cfg = AlloraVolConfig(
        network="testnet",
        cache_dir=tmp_path / "hl_allora",
        submit_transient_max_retries=2,
        submit_transient_retry_base_secs=1.0,
        submit_transient_retry_max_secs=5.0,
    )
    spec = resolve_topic_specs(["SOL"])[0]
    calls = 0
    delays: list[float] = []

    async def _always_full(_nonce: int, _seq: int | None = None) -> object:
        nonlocal calls
        calls += 1
        return _MempoolFull("mempool is full")

    async def _fake_sleep(delay: float) -> None:
        delays.append(delay)

    fake_worker = SimpleNamespace(use_case=SimpleNamespace(submit=_always_full), _ctx=None)
    worker_mod._wrap_use_case_transient_retry(fake_worker, spec, cfg, sleep_fn=_fake_sleep)
    res = asyncio.run(fake_worker.use_case.submit(303, None))

    assert isinstance(res, _MempoolFull)
    assert calls == 3  # 1 initial + 2 retries
    assert delays == [1.0, 1.5]

    state = read_json_safe(cfg.cache_dir / "state.json")
    assert isinstance(state, dict)
    entry = state["topics"][spec.name]
    assert entry["transient_retry_count"] == 2
    assert entry["transient_exhausted_count"] == 1
    assert int(entry.get("error_count") or 0) == 0


def test_query_onchain_submissions_parses_confirmed_unique_nonces(tmp_path: Path) -> None:
    from datetime import datetime, timezone
    import json

    import httpx

    from hl_quant.common.io import write_json_atomic

    cfg = AlloraVolConfig(network="testnet", cache_dir=tmp_path / "hl_allora")
    spec = resolve_topic_specs(["BTC"])[0]
    write_json_atomic(
        cfg.cache_dir / "state.json",
        {
            "network": "testnet",
            "worker_address": "allo1btc",
            "worker_addresses": {"BTC_15M_VOL": "allo1btc"},
            "topics": {},
        },
    )

    seen_pages = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_pages
        seen_pages += 1
        url_str = str(request.url)
        if "page=1" in url_str:
            body = {
                "tx_responses": [
                    {"txhash": "H1", "code": 0, "timestamp": "2026-12-30T11:30:00Z"},
                    {"txhash": "H2_DUP", "code": 0, "timestamp": "2026-12-30T11:25:00Z"},
                    {"txhash": "H3_FAIL", "code": 20, "timestamp": "2026-12-30T11:20:00Z"},
                    {"txhash": "H4_OTHER_TOPIC", "code": 0, "timestamp": "2026-12-30T11:15:00Z"},
                ],
                "txs": [
                    {
                        "body": {
                            "messages": [
                                {
                                    "@type": "/emissions.v10.InsertWorkerPayloadRequest",
                                    "sender": "allo1btc",
                                    "worker_data_bundle": {
                                        "topic_id": "79",
                                        "nonce": {"block_height": "500"},
                                    },
                                }
                            ]
                        }
                    },
                    {
                        "body": {
                            "messages": [
                                {
                                    "@type": "/emissions.v10.InsertWorkerPayloadRequest",
                                    "sender": "allo1btc",
                                    "worker_data_bundle": {
                                        "topic_id": "79",
                                        "nonce": {"block_height": "500"},
                                    },
                                }
                            ]
                        }
                    },
                    {
                        "body": {
                            "messages": [
                                {
                                    "@type": "/emissions.v10.InsertWorkerPayloadRequest",
                                    "sender": "allo1btc",
                                    "worker_data_bundle": {
                                        "topic_id": "79",
                                        "nonce": {"block_height": "499"},
                                    },
                                }
                            ]
                        }
                    },
                    {
                        "body": {
                            "messages": [
                                {
                                    "@type": "/emissions.v10.InsertWorkerPayloadRequest",
                                    "sender": "allo1btc",
                                    "worker_data_bundle": {
                                        "topic_id": "80",
                                        "nonce": {"block_height": "501"},
                                    },
                                }
                            ]
                        }
                    },
                ],
                "pagination": None,
                "total": "150",
            }
            return httpx.Response(200, json=body)

        body = {
            "tx_responses": [
                {"txhash": "H5_P2", "code": 0, "timestamp": "2026-12-30T10:00:00Z"},
                {"txhash": "H6_OLD", "code": 0, "timestamp": "2026-12-29T00:00:00Z"},
            ],
            "txs": [
                {
                    "body": {
                        "messages": [
                            {
                                "@type": "/emissions.v10.InsertWorkerPayloadRequest",
                                "sender": "allo1btc",
                                "worker_data_bundle": {
                                    "topic_id": "79",
                                    "nonce": {"block_height": "490"},
                                },
                            }
                        ]
                    }
                },
                {
                    "body": {
                        "messages": [
                            {
                                "@type": "/emissions.v10.InsertWorkerPayloadRequest",
                                "sender": "allo1btc",
                                "worker_data_bundle": {
                                    "topic_id": "79",
                                    "nonce": {"block_height": "100"},
                                },
                            }
                        ]
                    }
                },
            ],
            "pagination": None,
            "total": "150",
        }
        return httpx.Response(200, json=body)

    transport = httpx.MockTransport(_handler)
    with httpx.Client(transport=transport) as client:
        res = worker_mod.query_onchain_submissions(
            cfg,
            (spec,),
            hours=12.0,
            client=client,
            now_utc=datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc),
        )

    assert seen_pages == 2
    row = res["topics"][0]
    assert row["confirmed_txs"] == 3
    assert row["failed_txs"] == 1
    assert row["confirmed_unique_nonces"] == 2
    assert row["latest_confirmed_nonce"] == 500
    assert row["latest_confirmed_tx_hash"] == "H1"
    assert row["latest_confirmed_at_utc"] == "2026-12-30T11:30:00Z"
    assert row["confirmed_per_hour"] == round(2 / 12.0, 2)
    assert row["truncated"] is False
    assert json.loads(json.dumps(res)) == res

    # Verify truncated flag when total exceeds safety page cap without hitting cutoff.
    def _huge_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "tx_responses": [{"txhash": "H_BIG", "code": 0, "timestamp": "2026-12-30T11:55:00Z"}],
                "txs": [
                    {
                        "body": {
                            "messages": [
                                {
                                    "@type": "/emissions.v10.InsertWorkerPayloadRequest",
                                    "worker_data_bundle": {"topic_id": "79", "nonce": {"block_height": "900"}},
                                }
                            ]
                        }
                    }
                ],
                "total": "999",
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_huge_handler)) as client:
        res_trunc = worker_mod.query_onchain_submissions(
            cfg,
            (spec,),
            hours=12.0,
            client=client,
            now_utc=datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc),
        )
    assert res_trunc["topics"][0]["truncated"] is True


def _install_allora_sdk_error_stubs(monkeypatch: pytest.MonkeyPatch) -> tuple[type, type]:
    """Stub optional ``allora_sdk`` error types so tests run without the ``allora`` extra in CI."""
    import sys
    import types

    class _TxErrorBase(Exception):
        def __init__(
            self,
            codespace: str = "",
            code: int = 0,
            message: str = "",
            tx_hash: str | None = None,
        ) -> None:
            super().__init__(message)
            self.codespace = codespace
            self.code = code
            self.message = message
            self.tx_hash = tx_hash

    class AlreadySubmittedError(_TxErrorBase):
        pass

    class TxExpiredError(_TxErrorBase):
        pass

    sdk_mod = types.ModuleType("allora_sdk")
    sdk_worker_mod = types.ModuleType("allora_sdk.worker")
    sdk_types_mod = types.ModuleType("allora_sdk.worker.types")
    sdk_rpc_mod = types.ModuleType("allora_sdk.rpc_client")
    sdk_tx_mod = types.ModuleType("allora_sdk.rpc_client.tx_manager")
    sdk_types_mod.AlreadySubmittedError = AlreadySubmittedError  # type: ignore[attr-defined]
    sdk_tx_mod.TxExpiredError = TxExpiredError  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "allora_sdk", sdk_mod)
    monkeypatch.setitem(sys.modules, "allora_sdk.worker", sdk_worker_mod)
    monkeypatch.setitem(sys.modules, "allora_sdk.worker.types", sdk_types_mod)
    monkeypatch.setitem(sys.modules, "allora_sdk.rpc_client", sdk_rpc_mod)
    monkeypatch.setitem(sys.modules, "allora_sdk.rpc_client.tx_manager", sdk_tx_mod)
    return AlreadySubmittedError, TxExpiredError


def test_ema_once_per_window_treated_as_already_submitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    from types import SimpleNamespace

    from hl_quant.common.io import read_json_safe

    AlreadySubmittedError, _TxExpiredError = _install_allora_sdk_error_stubs(monkeypatch)

    class _FakeTxError(Exception):
        def __init__(self, codespace: str, code: int, message: str) -> None:
            super().__init__(message)
            self.codespace = codespace
            self.code = code

    cfg = AlloraVolConfig(
        network="testnet",
        cache_dir=tmp_path / "hl_allora",
        submit_transient_max_retries=4,
        submit_transient_retry_base_secs=1.0,
        submit_transient_retry_max_secs=5.0,
    )
    spec = resolve_topic_specs(["ETH"])[0]
    ema_err = _FakeTxError(
        "simulation",
        2,
        "Error planning inference admission: cannot update EMA more than once per window",
    )

    # Immediate EMA duplicate error: no retry, converted to AlreadySubmittedError with _hl_nonce.
    calls = 0
    sleeps: list[float] = []

    async def _only_ema(_nonce: int, _seq: int | None = None) -> object:
        nonlocal calls
        calls += 1
        return ema_err

    async def _fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    async def _open_window(_w: object, _n: int) -> bool:
        return False

    fake_worker = SimpleNamespace(use_case=SimpleNamespace(submit=_only_ema), _ctx=None)
    worker_mod._wrap_use_case_transient_retry(
        fake_worker,
        spec,
        cfg,
        sleep_fn=_fake_sleep,
        window_closed_fn=_open_window,
    )
    res = asyncio.run(fake_worker.use_case.submit(12275137, None))
    assert isinstance(res, AlreadySubmittedError)
    assert getattr(res, "_hl_nonce", None) == 12275137
    assert calls == 1
    assert sleeps == []

    # After a transient mempool_full rejection, EMA duplicate counts as recovered.
    seq = [_FakeTxError("sdk", 20, "mempool is full"), ema_err]
    idx = 0

    async def _mempool_then_ema(_nonce: int, _seq: int | None = None) -> object:
        nonlocal idx
        out = seq[idx]
        idx += 1
        return out

    fake_worker2 = SimpleNamespace(use_case=SimpleNamespace(submit=_mempool_then_ema), _ctx=None)
    worker_mod._wrap_use_case_transient_retry(
        fake_worker2,
        spec,
        cfg,
        sleep_fn=_fake_sleep,
        window_closed_fn=_open_window,
    )
    res2 = asyncio.run(fake_worker2.use_case.submit(12275197, None))
    assert isinstance(res2, AlreadySubmittedError)
    assert getattr(res2, "_hl_nonce", None) == 12275197
    assert idx == 2
    assert sleeps == [1.0]

    state = read_json_safe(cfg.cache_dir / "state.json")
    assert isinstance(state, dict)
    entry = state["topics"][spec.name]
    assert entry["transient_retry_count"] == 1
    assert entry["transient_recovered_count"] == 1


def test_unfulfilled_nonce_on_closed_window_aborts_and_short_circuits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    from types import SimpleNamespace

    _AlreadySubmittedError, TxExpiredError = _install_allora_sdk_error_stubs(monkeypatch)

    class _LagError(Exception):
        codespace = "simulation"
        code = 2

    class _ClosedTimeout(Exception):
        pass

    cfg = AlloraVolConfig(network="testnet", cache_dir=tmp_path / "hl_allora", submit_transient_max_retries=5)
    spec = resolve_topic_specs(["BTC"])[0]
    calls = 0
    sleeps: list[float] = []
    submitted: set[int] = set()

    async def _lag_submit(_nonce: int, _seq: int | None = None) -> object:
        nonlocal calls
        calls += 1
        return _LagError("unfulfilled nonce not found")

    async def _fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    async def _closed_window(_w: object, _n: int) -> bool:
        return True

    w1 = SimpleNamespace(use_case=SimpleNamespace(submit=_lag_submit), _ctx=None, submitted_nonces=submitted)
    worker_mod._wrap_use_case_transient_retry(
        w1,
        spec,
        cfg,
        sleep_fn=_fake_sleep,
        window_closed_fn=_closed_window,
    )
    r1 = asyncio.run(w1.use_case.submit(12275500, None))
    assert isinstance(r1, TxExpiredError)
    assert getattr(r1, "_hl_nonce", None) == 12275500
    assert 12275500 in submitted
    assert calls == 1
    assert sleeps == []

    # Second call for the closed nonce must short-circuit without calling orig_submit.
    r2 = asyncio.run(w1.use_case.submit(12275500, None))
    assert isinstance(r2, TxExpiredError)
    assert calls == 1

    # Timeout-height-closed error marks nonce closed and short-circuits subsequent calls.
    calls2 = 0
    submitted2: set[int] = set()

    async def _timeout_closed(_nonce: int, _seq: int | None = None) -> object:
        nonlocal calls2
        calls2 += 1
        return _ClosedTimeout(
            "broadcast ABC123 unconfirmed; timeout height 100 closed before inclusion could be resolved"
        )

    w2 = SimpleNamespace(use_case=SimpleNamespace(submit=_timeout_closed), _ctx=None, submitted_nonces=submitted2)
    worker_mod._wrap_use_case_transient_retry(
        w2,
        spec,
        cfg,
        sleep_fn=_fake_sleep,
    )
    t1 = asyncio.run(w2.use_case.submit(100, None))
    assert isinstance(t1, TxExpiredError)
    assert 100 in submitted2
    assert calls2 == 1

    t2 = asyncio.run(w2.use_case.submit(100, None))
    assert isinstance(t2, TxExpiredError)
    assert calls2 == 1


def test_account_sequence_mismatch_confirms_onchain_or_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    from types import SimpleNamespace

    from hl_quant.common.io import read_json_safe

    AlreadySubmittedError, _TxExpiredError = _install_allora_sdk_error_stubs(monkeypatch)

    class AccountSequenceMismatchError(Exception):
        pass

    cfg = AlloraVolConfig(
        network="testnet",
        cache_dir=tmp_path / "hl_allora",
        submit_transient_max_retries=3,
        submit_transient_retry_base_secs=1.0,
        submit_transient_retry_max_secs=5.0,
    )
    spec = resolve_topic_specs(["XRP"])[0]
    sleeps: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    async def _open_window(_w: object, _n: int) -> bool:
        return False

    # Case 1: Confirmed on-chain -> no retry, returns AlreadySubmittedError with confirmed hash.
    calls1 = 0

    async def _asm_only(_nonce: int, _seq: int | None = None) -> object:
        nonlocal calls1
        calls1 += 1
        return AccountSequenceMismatchError("account sequence mismatch, expected 5, got 4")

    async def _found_onchain(addr: str, nonce_int: int) -> str | None:
        assert addr == "allo1xrp"
        assert nonce_int == 12275642
        return "CONFIRMEDHASH99"

    w1 = SimpleNamespace(use_case=SimpleNamespace(submit=_asm_only), _ctx=None, address="allo1xrp")
    worker_mod._wrap_use_case_transient_retry(
        w1,
        spec,
        cfg,
        sleep_fn=_fake_sleep,
        window_closed_fn=_open_window,
        confirm_onchain_fn=_found_onchain,
    )
    r1 = asyncio.run(w1.use_case.submit(12275642, None))
    assert isinstance(r1, AlreadySubmittedError)
    assert getattr(r1, "_hl_confirmed_tx_hash", None) == "CONFIRMEDHASH99"
    assert getattr(r1, "_hl_nonce", None) == 12275642
    assert calls1 == 1
    assert sleeps == []

    # Case 2: Not found on-chain and window open -> retries with backoff and recovers.
    outcomes = [
        AccountSequenceMismatchError("account sequence mismatch, expected 6, got 5"),
        SimpleNamespace(tx_hash="OKHASH123", nonce=12275702),
    ]
    calls2 = 0

    async def _asm_then_ok(_nonce: int, _seq: int | None = None) -> object:
        nonlocal calls2
        out = outcomes[calls2]
        calls2 += 1
        return out

    async def _not_found(_addr: str, _nonce_int: int) -> str | None:
        return None

    w2 = SimpleNamespace(use_case=SimpleNamespace(submit=_asm_then_ok), _ctx=None, address="allo1xrp")
    worker_mod._wrap_use_case_transient_retry(
        w2,
        spec,
        cfg,
        sleep_fn=_fake_sleep,
        window_closed_fn=_open_window,
        confirm_onchain_fn=_not_found,
    )
    r2 = asyncio.run(w2.use_case.submit(12275702, None))
    assert getattr(r2, "tx_hash", None) == "OKHASH123"
    assert calls2 == 2
    assert sleeps == [1.0]

    state = read_json_safe(cfg.cache_dir / "state.json")
    assert isinstance(state, dict)
    entry = state["topics"][spec.name]
    assert entry["transient_retry_count"] == 1
    assert entry["transient_recovered_count"] == 1


def test_lookup_confirmed_nonce_onchain_filters_topic_nonce_and_code(tmp_path: Path) -> None:
    import httpx

    cfg = AlloraVolConfig(network="testnet", cache_dir=tmp_path / "hl_allora")
    spec = resolve_topic_specs(["SOL"])[0]  # topic_id=82

    def _make_payload(rows: list[tuple[str, int, str, str]]) -> dict[str, object]:
        return {
            "tx_responses": [{"txhash": h, "code": c} for h, c, _t, _n in rows],
            "txs": [
                {
                    "body": {
                        "messages": [
                            {
                                "@type": "/emissions.v10.InsertWorkerPayloadRequest",
                                "worker_data_bundle": {"topic_id": t, "nonce": {"block_height": n}},
                            }
                        ]
                    }
                }
                for _h, _c, t, n in rows
            ],
        }

    hit_payload = _make_payload(
        [
            ("FAIL_HASH", 2, "82", "555"),
            ("WRONG_TOPIC", 0, "80", "555"),
            ("WRONG_NONCE", 0, "82", "554"),
            ("MATCH_HASH", 0, "82", "555"),
        ]
    )
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=hit_payload))) as client:
        assert worker_mod._lookup_confirmed_nonce_onchain(cfg, spec, "allo1sol", 555, client=client) == "MATCH_HASH"

    miss_payload = _make_payload(
        [
            ("FAIL_HASH", 2, "82", "555"),
            ("WRONG_TOPIC", 0, "80", "555"),
            ("WRONG_NONCE", 0, "82", "554"),
        ]
    )
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=miss_payload))) as client:
        assert worker_mod._lookup_confirmed_nonce_onchain(cfg, spec, "allo1sol", 555, client=client) is None


def test_sdk_worker_passes_seq_retry_delay_caches_pred_per_nonce_and_records_epoch_nonce(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import sys
    import types

    AlreadySubmittedError, _TxExpiredError = _install_allora_sdk_error_stubs(monkeypatch)

    for bad_delay in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="account_sequence_retry_delay_secs"):
            AlloraVolConfig(account_sequence_retry_delay_secs=bad_delay)

    class _FakeFeeTier:
        PRIORITY = "priority"

    class _FakeTxError(Exception):
        pass

    predict_calls: list[int] = []

    def _fake_predict(*_a: object, **_kw: object) -> dict[str, float]:
        predict_calls.append(len(predict_calls) + 1)
        return {"pred_15m_vol": 0.002 + 0.0001 * len(predict_calls)}

    monkeypatch.setattr(worker_mod, "predict_topic_once", _fake_predict)

    captured_kwargs: list[dict[str, object]] = []
    confirmed_err = AlreadySubmittedError(
        codespace="simulation",
        code=2,
        tx_hash="CONFIRMEDTX1",
        message="confirmed",
    )
    confirmed_err._hl_nonce = 500  # type: ignore[attr-defined]
    confirmed_err._hl_confirmed_tx_hash = "CONFIRMEDTX1"  # type: ignore[attr-defined]

    plain_dup_err = AlreadySubmittedError(
        codespace="simulation",
        code=2,
        tx_hash=None,
        message="already submitted",
    )
    plain_dup_err._hl_nonce = 501  # type: ignore[attr-defined]

    class _FakeWorkerInstance:
        def __init__(self, run_fn: object) -> None:
            self._run_fn = run_fn

        async def run(self):  # type: ignore[no-untyped-def]
            # Same nonce twice must hit cache; new nonce triggers a fresh predict_topic_once call.
            v1 = await self._run_fn(types.SimpleNamespace(nonce=500))  # type: ignore[operator]
            v2 = await self._run_fn(types.SimpleNamespace(nonce=500))  # type: ignore[operator]
            v3 = await self._run_fn(types.SimpleNamespace(nonce=501))  # type: ignore[operator]
            assert v1 == v2
            assert v3 != v1
            yield confirmed_err
            yield plain_dup_err

    class _FakeAlloraWorker:
        @staticmethod
        def inferer(**kwargs: object) -> _FakeWorkerInstance:
            captured_kwargs.append(dict(kwargs))
            return _FakeWorkerInstance(kwargs["run"])

    class _FakeNetworkConfig:
        @staticmethod
        def testnet(**_kwargs: object) -> str:
            return "testnet-cfg"

        @staticmethod
        def mainnet(**_kwargs: object) -> str:
            return "mainnet-cfg"

    class _FakeWalletConfig:
        def __init__(self, mnemonic_file: str) -> None:
            self.mnemonic_file = mnemonic_file

    sdk_mod = types.ModuleType("allora_sdk")
    sdk_rpc_mod = types.ModuleType("allora_sdk.rpc_client")
    sdk_tx_mod = types.ModuleType("allora_sdk.rpc_client.tx_manager")
    sdk_mod.AlloraNetworkConfig = _FakeNetworkConfig  # type: ignore[attr-defined]
    sdk_mod.AlloraWalletConfig = _FakeWalletConfig  # type: ignore[attr-defined]
    sdk_mod.AlloraWorker = _FakeAlloraWorker  # type: ignore[attr-defined]
    sdk_tx_mod.FeeTier = _FakeFeeTier  # type: ignore[attr-defined]
    sdk_tx_mod.TxError = _FakeTxError  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "allora_sdk", sdk_mod)
    monkeypatch.setitem(sys.modules, "allora_sdk.rpc_client", sdk_rpc_mod)
    monkeypatch.setitem(sys.modules, "allora_sdk.rpc_client.tx_manager", sdk_tx_mod)

    cfg = AlloraVolConfig(network="testnet", cache_dir=tmp_path / "hl_allora", wallet_dir=tmp_path / "secrets")
    spec = resolve_topic_specs(["BTC"])[0]
    asyncio.run(
        worker_mod._run_sdk_topic_worker(
            spec,
            cfg,
            wallet_path=tmp_path / "secrets" / "wallet_testnet.mnemonic",
            api_key="forge_test_key",
            submission_lock=asyncio.Lock(),
            show_banner=False,
            start_delay_s=0.0,
            retry_delay_s=0.0,
            max_retries=1,
        )
    )

    assert len(predict_calls) == 2
    assert captured_kwargs[0]["account_sequence_retry_delay"] == pytest.approx(1.5)
    st = load_allora_status(cfg, (spec,))
    entry = st["topics"][0]["latest_prediction"]
    assert entry["submissions_count"] == 1
    assert entry["last_tx_hash"] == "CONFIRMEDTX1"
    assert entry["already_submitted_count"] == 1
    assert entry["last_nonce"] == 501


def test_live_logging_uses_utc_gmtime_converter(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util
    import logging
    import time

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "analytics" / "run_hl_allora_vol.py"
    spec = importlib.util.spec_from_file_location("run_hl_allora_vol_test_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.setattr(logging.Formatter, "converter", staticmethod(time.localtime))
    monkeypatch.setattr(logging, "basicConfig", lambda **_kw: None)
    mod._configure_live_logging()
    assert logging.Formatter.converter is time.gmtime


def test_hybrid_vol_model_causal_variance_calibration_and_v2_compat(tmp_path: Path) -> None:
    """Strictly causal inner-OOF calibration runs when n >= cal_min_samples and preserves v2 load compat."""
    import pickle

    spot = _make_synthetic_spot_1m(n=6000, seed=53)
    perp_5m, oi_5m, taker_5m = _make_synthetic_5m(spot, seed=59)
    sf = build_spot_vol_features(spot)
    mf = build_microstructure_features(spot, perp_5m=perp_5m, oi_5m=oi_5m, taker_5m=taker_5m)
    y = compute_volatility_target(spot["close"], horizon_bars=15)

    idx = np.arange(0, len(spot), 5)
    Xs = sf.iloc[idx].to_numpy(dtype=np.float64)
    Xm = mf.iloc[idx].to_numpy(dtype=np.float64)
    yv = y.iloc[idx].to_numpy(dtype=np.float64)
    valid = np.isfinite(yv) & (yv > 0.0) & np.all(np.isfinite(Xs), axis=1) & np.all(np.isfinite(Xm), axis=1)
    Xs, Xm, yv = Xs[valid], Xm[valid], yv[valid]
    assert len(yv) >= 1000

    m_uncal = HybridVolModel(
        spot_cols=list(sf.columns),
        micro_cols=list(mf.columns),
        calibrate_variance=False,
    ).fit(Xs, Xm, yv)
    assert m_uncal.cal_power_ == 1.0
    assert m_uncal.cal_scale_ == 1.0

    m_cal = HybridVolModel(
        spot_cols=list(sf.columns),
        micro_cols=list(mf.columns),
        calibrate_variance=True,
        cal_min_samples=1000,
    ).fit(Xs, Xm, yv)
    preds = m_cal.predict(Xs, Xm)
    assert np.all(np.isfinite(preds))
    assert np.all(preds >= m_cal.floor_)
    assert np.all(preds <= m_cal.cap_)
    assert 1.0 <= m_cal.cal_power_ <= 1.40

    pkl_cal = tmp_path / "cal_v3.pkl"
    m_cal.save(pkl_cal)
    reloaded = HybridVolModel.load(pkl_cal)
    np.testing.assert_allclose(preds, reloaded.predict(Xs, Xm), rtol=0.0, atol=0.0)

    # Legacy schema_version=2 payload missing cal_* attributes still loads and predicts identically.
    legacy = HybridVolModel(
        spot_cols=m_uncal.spot_cols,
        micro_cols=m_uncal.micro_cols,
        schema_version=2,
        scaler=m_uncal.scaler,
        ridge=m_uncal.ridge,
        hgb_gamma=m_uncal.hgb_gamma,
        nonlinear_backend_=m_uncal.nonlinear_backend_,
        floor_=m_uncal.floor_,
        cap_=m_uncal.cap_,
    )
    for attr in ("cal_log_center_", "cal_power_", "cal_scale_"):
        delattr(legacy, attr)
    pkl_v2 = tmp_path / "legacy_v2.pkl"
    with pkl_v2.open("wb") as fh:
        pickle.dump({"schema_version": 2, "model": legacy}, fh)
    loaded_v2 = HybridVolModel.load(pkl_v2)
    np.testing.assert_allclose(m_uncal.predict(Xs[:20], Xm[:20]), loaded_v2.predict(Xs[:20], Xm[:20]), rtol=0.0, atol=0.0)

    # Pre-calibration clipping parity: raw blend below floor_ must clip to floor_ BEFORE scaling.
    m_clip = HybridVolModel(
        spot_cols=m_uncal.spot_cols,
        micro_cols=m_uncal.micro_cols,
        scaler=m_uncal.scaler,
        ridge=m_uncal.ridge,
        hgb_gamma=m_uncal.hgb_gamma,
        floor_=0.001,
        cap_=0.05,
        cal_log_center_=float(np.log(0.001)),
        cal_power_=1.0,
        cal_scale_=2.0,
    )
    raw_clipped = m_clip._predict_raw_clipped(Xs[:20], Xm[:20])
    assert np.all(raw_clipped >= 0.001)
    cal_out = m_clip.predict(Xs[:20], Xm[:20])
    np.testing.assert_allclose(cal_out, np.clip(raw_clipped * 2.0, 0.001, 0.05), rtol=1e-12)


def test_config_v4_defaults_effective_grpc_urls_and_validations(monkeypatch: pytest.MonkeyPatch) -> None:
    from hl_quant.apps.allora.config import (
        ALLORA_GRPC_URL_ENV_VAR,
        ALLORA_GRPC_URLS_ENV_VAR,
        DEFAULT_TESTNET_GRPC_URLS,
    )

    monkeypatch.delenv(ALLORA_GRPC_URL_ENV_VAR, raising=False)
    monkeypatch.delenv(ALLORA_GRPC_URLS_ENV_VAR, raising=False)

    cfg = AlloraVolConfig.from_env(network="testnet")
    assert cfg.polling_interval_secs == 10
    assert cfg.congestion_aware_fees is False
    assert cfg.simulate_gas_from_start is False
    assert cfg.base_gas == 220_000
    assert cfg.gas_adjustment == pytest.approx(1.2)
    assert cfg.sanity_check_enabled is False
    assert cfg.account_sequence_retry_delay_secs == pytest.approx(1.5)
    assert cfg.query_timeout_secs == 12
    assert cfg.gas_price_cache_ttl_secs == 60
    assert cfg.grpc_max_connection_age_secs == 7200
    assert cfg.grpc_drain_window_secs == 30
    assert cfg.effective_grpc_urls == DEFAULT_TESTNET_GRPC_URLS

    mainnet_cfg = AlloraVolConfig.from_env(network="mainnet")
    assert mainnet_cfg.effective_grpc_urls == ()

    monkeypatch.setenv(ALLORA_GRPC_URL_ENV_VAR, "grpc+https://primary.node:443")
    monkeypatch.setenv(
        ALLORA_GRPC_URLS_ENV_VAR,
        "grpc+https://primary.node:443, grpc+http://backup1.node:26790 , grpc+https://backup2.node:443,",
    )
    custom = AlloraVolConfig.from_env(network="testnet")
    assert custom.effective_grpc_urls == (
        "grpc+https://primary.node:443",
        "grpc+http://backup1.node:26790",
        "grpc+https://backup2.node:443",
    )

    by_asset = {s.asset: s for s in DEFAULT_VOL_TOPICS}
    assert by_asset["SOL"].use_btc_spillover is True

    with pytest.raises(ValueError, match="base_gas"):
        AlloraVolConfig(base_gas=0)
    with pytest.raises(ValueError, match="gas_adjustment"):
        AlloraVolConfig(gas_adjustment=0.9)
    with pytest.raises(ValueError, match="query_timeout_secs"):
        AlloraVolConfig(query_timeout_secs=0)
    with pytest.raises(ValueError, match="gas_price_cache_ttl_secs"):
        AlloraVolConfig(gas_price_cache_ttl_secs=0)
    with pytest.raises(ValueError, match="grpc_max_connection_age_secs"):
        AlloraVolConfig(grpc_max_connection_age_secs=10)
    with pytest.raises(ValueError, match="grpc_drain_window_secs"):
        AlloraVolConfig(grpc_drain_window_secs=0)


def test_fetch_deribit_dvol_daily_and_binance_funding_series(tmp_path: Path) -> None:
    import httpx

    from hl_quant.apps.allora.data_feed import (
        MS_PER_DAY,
        MS_PER_HOUR,
        fetch_binance_funding_series,
        fetch_deribit_dvol_daily,
    )

    now_ms = 1_798_569_600_000  # aligned UTC midnight
    day_prev = now_ms - 2 * MS_PER_DAY
    day_last = now_ms - MS_PER_DAY

    def _dvol_handler(req: httpx.Request) -> httpx.Response:
        assert req.url.params["currency"] == "ETH"
        assert req.url.params["resolution"] == "1D"
        return httpx.Response(
            200,
            json={
                "result": {
                    "data": [
                        [day_prev, 55.0, 58.0, 54.0, 56.5],
                        [day_last, 56.5, 62.0, 56.0, 60.0],
                    ]
                }
            },
        )

    dvol_cache = tmp_path / "ETH_dvol_1d.parquet"
    with httpx.Client(transport=httpx.MockTransport(_dvol_handler)) as client:
        dvol = fetch_deribit_dvol_daily(
            "ETH",
            cache_path=dvol_cache,
            lookback_days=10,
            client=client,
            now_ms=now_ms,
        )
    assert len(dvol) == 2
    assert str(dvol.index.tz) == "UTC"  # type: ignore[attr-defined]
    assert dvol.iloc[0] == pytest.approx(0.565)
    assert dvol.iloc[1] == pytest.approx(0.60)
    assert dvol_cache.is_file()

    # Failure with no cache degrades cleanly to empty Series.
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(500))) as client:
        empty_dvol = fetch_deribit_dvol_daily(
            "BTC",
            cache_path=tmp_path / "BTC_missing_dvol.parquet",
            lookback_days=10,
            client=client,
            now_ms=now_ms,
        )
    assert isinstance(empty_dvol, pd.Series) and empty_dvol.empty

    # Binance funding series with pagination.
    t1 = now_ms - 16 * MS_PER_HOUR
    t2 = now_ms - 8 * MS_PER_HOUR
    fund_cache = tmp_path / "BTCUSDT_funding_1h.parquet"

    def _fund_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[
                {"symbol": "BTCUSDT", "fundingTime": t1, "fundingRate": "0.00010000"},
                {"symbol": "BTCUSDT", "fundingTime": t2, "fundingRate": "-0.00025000"},
            ],
        )

    with httpx.Client(transport=httpx.MockTransport(_fund_handler)) as client:
        fund = fetch_binance_funding_series(
            "BTCUSDT",
            cache_path=fund_cache,
            lookback_days=5,
            client=client,
            now_ms=now_ms,
        )
    assert len(fund) == 2
    assert str(fund.index.tz) == "UTC"  # type: ignore[attr-defined]
    assert fund.iloc[0] == pytest.approx(0.0001)
    assert fund.iloc[1] == pytest.approx(-0.00025)
    assert fund_cache.is_file()

    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(502))) as client:
        empty_fund = fetch_binance_funding_series(
            "SOLUSDT",
            cache_path=tmp_path / "SOL_missing_fund.parquet",
            lookback_days=5,
            client=client,
            now_ms=now_ms,
        )
    assert isinstance(empty_fund, pd.Series) and empty_fund.empty


def test_build_spot_vol_features_utc_safe_with_tz_naive_series() -> None:
    spot = _make_synthetic_spot_1m(n=3000, seed=61)
    ts_utc = pd.DatetimeIndex(pd.to_datetime(spot["open_ms"], unit="ms", utc=True))
    day0 = ts_utc[0].floor("D").tz_localize(None)
    day1 = day0 + pd.Timedelta(days=1)

    # tz-naive daily DVOL with duplicate index entries; groupby(last) + shift(1) applies day0 to day1.
    dvol_naive = pd.Series([0.41, 0.55, 0.88], index=pd.DatetimeIndex([day0, day0, day1]))
    hr0 = ts_utc[0].floor("h").tz_localize(None)
    hr1 = hr0 + pd.Timedelta(hours=1)
    fund_naive = pd.Series([0.0002, -0.0004], index=pd.DatetimeIndex([hr0, hr1]))

    feats = build_spot_vol_features(spot, dvol_daily=dvol_naive, funding_1h=fund_naive)
    assert "dvol_lag1d" in feats.columns
    assert "fund_1h_lag" in feats.columns
    assert "abs_fund_1h_lag" in feats.columns

    # On day0 there is no prior day DVOL -> filled with 0.0; on day1 it must equal day0's last value (0.55).
    on_day0 = ts_utc.floor("D") == day0.tz_localize("UTC")
    on_day1 = ts_utc.floor("D") == day1.tz_localize("UTC")
    assert (feats.loc[on_day0, "dvol_lag1d"] == 0.0).all()
    assert np.allclose(feats.loc[on_day1, "dvol_lag1d"].to_numpy(dtype=np.float64), 0.55)

    on_hr1 = ts_utc.floor("h") == hr1.tz_localize("UTC")
    assert np.allclose(feats.loc[on_hr1, "fund_1h_lag"].to_numpy(dtype=np.float64), 0.0002)
    assert np.allclose(feats.loc[on_hr1, "abs_fund_1h_lag"].to_numpy(dtype=np.float64), 0.0002)


def test_transient_submit_grpc_error_and_timeout_classification() -> None:
    from types import SimpleNamespace

    class GRPCError(Exception):
        def __init__(self, status_name: str) -> None:
            super().__init__(status_name)
            self.status = SimpleNamespace(name=status_name)

    class TxTimeoutError(Exception):
        pass

    for status in ("CANCELLED", "DEADLINE_EXCEEDED", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "ABORTED"):
        assert worker_mod._classify_transient_submit_error(GRPCError(status)) == "grpc_transient"
    assert worker_mod._classify_transient_submit_error(GRPCError("INVALID_ARGUMENT")) is None
    assert worker_mod._classify_transient_submit_error(TimeoutError("timed out")) == "timeout_deadline_exceeded"
    assert worker_mod._classify_transient_submit_error(TxTimeoutError("tx timeout")) is None


def test_tx_timeout_and_unfulfilled_nonce_confirm_onchain_and_clean_expired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    from types import SimpleNamespace

    from hl_quant.common.io import read_json_safe

    AlreadySubmittedError, TxExpiredError = _install_allora_sdk_error_stubs(monkeypatch)

    class TxTimeoutError(Exception):
        def __init__(self, message: str, tx_hash: str | None = None) -> None:
            super().__init__(f"TxError: codespace=sdk code=31 msg={message}")
            self.message = message
            self.tx_hash = tx_hash

    class _LagError(Exception):
        codespace = "simulation"
        code = 2

    cfg = AlloraVolConfig(network="testnet", cache_dir=tmp_path / "hl_allora", submit_transient_max_retries=2)
    spec = resolve_topic_specs(["BTC"])[0]

    # 1. Clean _to_tx_expired_error extracts .message without nested "TxError: codespace=..." prefix.
    cleaned = worker_mod._to_tx_expired_error(
        TxTimeoutError("timeout height 999 closed before inclusion"), nonce=999
    )
    assert isinstance(cleaned, TxExpiredError)
    assert "TxError:" not in str(cleaned)
    assert "timeout height 999 closed" in str(cleaned)

    # 2. TxTimeoutError with "timeout height ... closed" still checks on-chain confirmation FIRST.
    async def _no_nonce_hit(_addr: str, _nonce: int) -> str | None:
        return None

    async def _hash_hit(tx_hash: str) -> bool:
        return tx_hash == "TXHASH_CONFIRMED_1"

    async def _timeout_closed_err(_n: int, _s: int | None = None) -> object:
        return TxTimeoutError("timeout height 555 closed before inclusion", tx_hash="TXHASH_CONFIRMED_1")

    w1 = SimpleNamespace(use_case=SimpleNamespace(submit=_timeout_closed_err), _ctx=None, address="allo1btc")
    worker_mod._wrap_use_case_transient_retry(
        w1,
        spec,
        cfg,
        confirm_onchain_fn=_no_nonce_hit,
        confirm_tx_hash_fn=_hash_hit,
    )
    r1 = asyncio.run(w1.use_case.submit(555, None))
    assert isinstance(r1, AlreadySubmittedError)
    assert getattr(r1, "_hl_confirmed_tx_hash", None) == "TXHASH_CONFIRMED_1"

    # 3. Unconfirmed TxTimeoutError with closed window converts to clean TxExpiredError and marks closed.
    submitted2: set[int] = set()

    async def _hash_miss(_tx_hash: str) -> bool:
        return False

    async def _timeout_unconfirmed(_n: int, _s: int | None = None) -> object:
        return TxTimeoutError("timeout height 556 closed before inclusion", tx_hash="TXHASH_MISS")

    w2 = SimpleNamespace(
        use_case=SimpleNamespace(submit=_timeout_unconfirmed),
        _ctx=None,
        address="allo1btc",
        submitted_nonces=submitted2,
    )
    worker_mod._wrap_use_case_transient_retry(
        w2,
        spec,
        cfg,
        confirm_onchain_fn=_no_nonce_hit,
        confirm_tx_hash_fn=_hash_miss,
    )
    r2 = asyncio.run(w2.use_case.submit(556, None))
    assert isinstance(r2, TxExpiredError)
    assert "TxError:" not in str(r2)
    assert 556 in submitted2

    # 4. unfulfilled_nonce_lag checks on-chain confirmation before retrying.
    async def _nonce_hit(addr: str, nonce_int: int) -> str | None:
        assert addr == "allo1btc" and nonce_int == 557
        return "NONCE_LAG_CONFIRMED"

    async def _lag_submit(_n: int, _s: int | None = None) -> object:
        return _LagError("unfulfilled nonce not found")

    w3 = SimpleNamespace(use_case=SimpleNamespace(submit=_lag_submit), _ctx=None, address="allo1btc")
    worker_mod._wrap_use_case_transient_retry(
        w3,
        spec,
        cfg,
        confirm_onchain_fn=_nonce_hit,
    )
    r3 = asyncio.run(w3.use_case.submit(557, None))
    assert isinstance(r3, AlreadySubmittedError)
    assert getattr(r3, "_hl_confirmed_tx_hash", None) == "NONCE_LAG_CONFIRMED"

    # 5. expired telemetry event does NOT increment error_count or overwrite last_error.
    worker_mod._record_submit_telemetry(cfg, spec, event="error", error="boom")
    worker_mod._record_submit_telemetry(cfg, spec, event="expired", nonce=558)
    state = read_json_safe(cfg.cache_dir / "state.json")
    assert isinstance(state, dict)
    entry = state["topics"][spec.name]
    assert entry["expired_count"] == 1
    assert entry["last_expired_nonce"] == 558
    assert entry["error_count"] == 1
    assert entry["last_error"] == "boom"


def test_sdk_worker_rotates_grpc_url_on_consecutive_transport_failures_and_handles_expired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import sys
    import types

    _AlreadySubmittedError, TxExpiredError = _install_allora_sdk_error_stubs(monkeypatch)

    class _FakeFeeTier:
        PRIORITY = "priority"

    class _FakeTxError(Exception):
        pass

    seen_urls: list[str] = []
    seen_net_cfgs: list[_FakeNetObj] = []
    seen_inferer_kwargs: list[dict[str, object]] = []
    events = {"stopped": 0, "closed": 0, "runs": 0}

    class _FakeNetObj:
        def __init__(self, url: str) -> None:
            self.url = url
            self.query_timeout_secs = 0

    class _FakeNetworkConfig:
        @staticmethod
        def testnet(**kwargs: object) -> _FakeNetObj:
            obj = _FakeNetObj(str(kwargs.get("url") or ""))
            seen_urls.append(obj.url)
            seen_net_cfgs.append(obj)
            return obj

        @staticmethod
        def mainnet(**kwargs: object) -> _FakeNetObj:
            obj = _FakeNetObj(str(kwargs.get("url") or ""))
            seen_urls.append(obj.url)
            seen_net_cfgs.append(obj)
            return obj

    class _FakeWalletConfig:
        def __init__(self, mnemonic_file: str) -> None:
            self.mnemonic_file = mnemonic_file

    class _FakeClient:
        async def close(self) -> None:
            events["closed"] += 1

    class _FakeWorkerInstance:
        def __init__(self) -> None:
            self.client = _FakeClient()

        def stop(self) -> None:
            events["stopped"] += 1

        async def run(self):  # type: ignore[no-untyped-def]
            events["runs"] += 1
            if events["runs"] == 1:
                expired = TxExpiredError(codespace="sdk", code=30, message="window closed")
                expired._hl_nonce = 700  # type: ignore[attr-defined]
                yield expired
                yield TimeoutError("grpc timeout 1")
                yield TimeoutError("grpc timeout 2")
            else:
                yield types.SimpleNamespace(
                    submission=0.002,
                    tx_result=types.SimpleNamespace(txhash="FAILOVER_OK", height=701),
                )

    class _FakeAlloraWorker:
        @staticmethod
        def inferer(**kwargs: object) -> _FakeWorkerInstance:
            seen_inferer_kwargs.append(dict(kwargs))
            return _FakeWorkerInstance()

    sdk_mod = types.ModuleType("allora_sdk")
    sdk_rpc_mod = types.ModuleType("allora_sdk.rpc_client")
    sdk_tx_mod = types.ModuleType("allora_sdk.rpc_client.tx_manager")
    sdk_mod.AlloraNetworkConfig = _FakeNetworkConfig  # type: ignore[attr-defined]
    sdk_mod.AlloraWalletConfig = _FakeWalletConfig  # type: ignore[attr-defined]
    sdk_mod.AlloraWorker = _FakeAlloraWorker  # type: ignore[attr-defined]
    sdk_tx_mod.FeeTier = _FakeFeeTier  # type: ignore[attr-defined]
    sdk_tx_mod.TxError = _FakeTxError  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "allora_sdk", sdk_mod)
    monkeypatch.setitem(sys.modules, "allora_sdk.rpc_client", sdk_rpc_mod)
    monkeypatch.setitem(sys.modules, "allora_sdk.rpc_client.tx_manager", sdk_tx_mod)

    cfg = AlloraVolConfig(
        network="testnet",
        cache_dir=tmp_path / "hl_allora",
        wallet_dir=tmp_path / "secrets",
        grpc_urls=("grpc+http://node-a:26790", "grpc+https://node-b:443"),
        query_timeout_secs=12,
    )
    spec = resolve_topic_specs(["BTC"])[0]
    asyncio.run(
        worker_mod._run_sdk_topic_worker(
            spec,
            cfg,
            wallet_path=tmp_path / "secrets" / "wallet_testnet.mnemonic",
            api_key="forge_test_key",
            submission_lock=asyncio.Lock(),
            show_banner=False,
            start_delay_s=0.0,
            retry_delay_s=0.0,
            max_retries=3,
        )
    )

    assert seen_urls == ["grpc+http://node-a:26790", "grpc+https://node-b:443"]
    assert all(nc.query_timeout_secs == 12 for nc in seen_net_cfgs)
    assert seen_inferer_kwargs[0]["simulate_gas_from_start"] is False
    assert seen_inferer_kwargs[0]["base_gas"] == 220_000
    assert seen_inferer_kwargs[0]["gas_adjustment"] == pytest.approx(1.2)
    assert seen_inferer_kwargs[0]["account_sequence_retry_delay"] == pytest.approx(1.5)
    assert events["stopped"] == 1
    assert events["closed"] == 2

    st = load_allora_status(cfg, (spec,))
    entry = st["topics"][0]["latest_prediction"]
    assert entry["expired_count"] == 1
    assert entry["last_expired_nonce"] == 700
    assert entry["error_count"] == 2  # only the two TimeoutErrors, NOT the TxExpiredError
    assert entry["submissions_count"] == 1
    assert entry["last_tx_hash"] == "FAILOVER_OK"


def test_lookup_tx_confirmed_by_hash_handles_numeric_zero_missing_and_nonzero(tmp_path: Path) -> None:
    import httpx

    cfg = AlloraVolConfig(network="testnet", cache_dir=tmp_path / "hl_allora")

    def _check(payload: dict[str, object]) -> bool:
        with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=payload))) as client:
            return worker_mod._lookup_tx_confirmed_by_hash(cfg, "TXHASH1", client=client)

    assert _check({"tx_response": {"code": 0}}) is True
    assert _check({"tx_response": {"code": "0"}}) is True
    assert _check({"tx_response": {}}) is False
    assert _check({"tx_response": {"code": None}}) is False
    assert _check({"tx_response": {"code": 2}}) is False


def test_sparse_8h_funding_uses_1h_timestamp_lag_not_8h_positional_shift() -> None:
    spot = _make_synthetic_spot_1m(n=1200, seed=71)
    # Force timestamps aligned cleanly starting at 2026-12-30T00:00:00Z.
    start_ms = int(pd.Timestamp("2026-12-30T00:00:00Z").value // 1_000_000)
    spot = spot.copy()
    spot["open_ms"] = start_ms + np.arange(len(spot), dtype=np.int64) * 60_000
    ts_utc = pd.DatetimeIndex(pd.to_datetime(spot["open_ms"], unit="ms", utc=True))

    # Sparse 8h Binance funding settlements at 00:00, 08:00, and 16:00 UTC.
    funding_8h = pd.Series(
        [0.0001, 0.0005, -0.0003],
        index=pd.DatetimeIndex(
            [
                "2026-12-30T00:00:00Z",
                "2026-12-30T08:00:00Z",
                "2026-12-30T16:00:00Z",
            ]
        ),
    )
    feats = build_spot_vol_features(spot, funding_1h=funding_8h)

    at_0830 = ts_utc == pd.Timestamp("2026-12-30T08:30:00Z")
    at_0900 = ts_utc == pd.Timestamp("2026-12-30T09:00:00Z")
    at_1630 = ts_utc == pd.Timestamp("2026-12-30T16:30:00Z")
    at_1700 = ts_utc == pd.Timestamp("2026-12-30T17:00:00Z")

    # 08:00 rate (0.0005) must NOT leak at 08:30 (still 00:00 rate = 0.0001),
    # and MUST be active by 09:00 (1h lag, NOT delayed until 16:00).
    assert np.allclose(feats.loc[at_0830, "fund_1h_lag"].to_numpy(dtype=np.float64), 0.0001)
    assert np.allclose(feats.loc[at_0900, "fund_1h_lag"].to_numpy(dtype=np.float64), 0.0005)
    assert np.allclose(feats.loc[at_1630, "fund_1h_lag"].to_numpy(dtype=np.float64), 0.0005)
    assert np.allclose(feats.loc[at_1700, "fund_1h_lag"].to_numpy(dtype=np.float64), -0.0003)


def test_connection_refused_and_reset_trigger_grpc_failover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import sys
    import types

    from hl_quant.apps.allora.submit_guard import _is_transport_failure

    assert _is_transport_failure(ConnectionRefusedError("refused")) is True
    assert _is_transport_failure(ConnectionResetError("reset")) is True
    assert _is_transport_failure(ValueError("bad value")) is False

    _install_allora_sdk_error_stubs(monkeypatch)

    class _FakeFeeTier:
        PRIORITY = "priority"

    class _FakeTxError(Exception):
        pass

    seen_urls: list[str] = []
    runs = {"count": 0}

    class _FakeNetObj:
        def __init__(self, url: str) -> None:
            self.url = url
            self.query_timeout_secs = 0

    class _FakeNetworkConfig:
        @staticmethod
        def testnet(**kwargs: object) -> _FakeNetObj:
            obj = _FakeNetObj(str(kwargs.get("url") or ""))
            seen_urls.append(obj.url)
            return obj

        @staticmethod
        def mainnet(**kwargs: object) -> _FakeNetObj:
            obj = _FakeNetObj(str(kwargs.get("url") or ""))
            seen_urls.append(obj.url)
            return obj

    class _FakeWalletConfig:
        def __init__(self, mnemonic_file: str) -> None:
            self.mnemonic_file = mnemonic_file

    class _FakeWorkerInstance:
        async def run(self):  # type: ignore[no-untyped-def]
            runs["count"] += 1
            if runs["count"] == 1:
                yield ConnectionRefusedError("connect refused")
                yield ConnectionResetError("connection reset by peer")
            else:
                yield types.SimpleNamespace(
                    submission=0.002,
                    tx_result=types.SimpleNamespace(txhash="TCP_FAILOVER_OK", height=801),
                )

    class _FakeAlloraWorker:
        @staticmethod
        def inferer(**_kwargs: object) -> _FakeWorkerInstance:
            return _FakeWorkerInstance()

    sdk_mod = types.ModuleType("allora_sdk")
    sdk_rpc_mod = types.ModuleType("allora_sdk.rpc_client")
    sdk_tx_mod = types.ModuleType("allora_sdk.rpc_client.tx_manager")
    sdk_mod.AlloraNetworkConfig = _FakeNetworkConfig  # type: ignore[attr-defined]
    sdk_mod.AlloraWalletConfig = _FakeWalletConfig  # type: ignore[attr-defined]
    sdk_mod.AlloraWorker = _FakeAlloraWorker  # type: ignore[attr-defined]
    sdk_tx_mod.FeeTier = _FakeFeeTier  # type: ignore[attr-defined]
    sdk_tx_mod.TxError = _FakeTxError  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "allora_sdk", sdk_mod)
    monkeypatch.setitem(sys.modules, "allora_sdk.rpc_client", sdk_rpc_mod)
    monkeypatch.setitem(sys.modules, "allora_sdk.rpc_client.tx_manager", sdk_tx_mod)

    cfg = AlloraVolConfig(
        network="testnet",
        cache_dir=tmp_path / "hl_allora",
        wallet_dir=tmp_path / "secrets",
        grpc_urls=("grpc+http://dead-node:26790", "grpc+https://live-node:443"),
    )
    spec = resolve_topic_specs(["BTC"])[0]
    asyncio.run(
        worker_mod._run_sdk_topic_worker(
            spec,
            cfg,
            wallet_path=tmp_path / "secrets" / "wallet_testnet.mnemonic",
            api_key="forge_test_key",
            submission_lock=asyncio.Lock(),
            show_banner=False,
            start_delay_s=0.0,
            retry_delay_s=0.0,
            max_retries=3,
        )
    )
    assert seen_urls == ["grpc+http://dead-node:26790", "grpc+https://live-node:443"]
    st = load_allora_status(cfg, (spec,))
    entry = st["topics"][0]["latest_prediction"]
    assert entry["last_tx_hash"] == "TCP_FAILOVER_OK"


def test_wrap_tx_manager_wait_timeout_clamps_and_is_idempotent(tmp_path: Path) -> None:
    import asyncio
    from datetime import timedelta
    import types
    from hl_quant.apps.allora.submit_guard import _wrap_tx_manager_wait_timeout

    seen_timeouts: list[object] = []

    class _FakeTxManager:
        async def wait_for_tx(
            self,
            tx_hash: str,
            timeout: object = None,
            poll_period: object = None,
        ) -> str:
            seen_timeouts.append((tx_hash, timeout, poll_period))
            return "OK"

    worker = types.SimpleNamespace(client=types.SimpleNamespace(tx_manager=_FakeTxManager()))
    cfg = AlloraVolConfig(network="testnet", cache_dir=tmp_path / "hl_allora", tx_wait_min_timeout_secs=65.0)
    _wrap_tx_manager_wait_timeout(worker, cfg)
    wrapped_once = worker.client.tx_manager.wait_for_tx
    _wrap_tx_manager_wait_timeout(worker, cfg)
    assert worker.client.tx_manager.wait_for_tx is wrapped_once

    asyncio.run(worker.client.tx_manager.wait_for_tx("H1", timeout=timedelta(seconds=30), poll_period=timedelta(seconds=2)))
    asyncio.run(worker.client.tx_manager.wait_for_tx("H2", timeout=None))
    asyncio.run(worker.client.tx_manager.wait_for_tx("H3", timeout=timedelta(seconds=90)))
    asyncio.run(worker.client.tx_manager.wait_for_tx("H4", timeout=15))

    assert seen_timeouts == [
        ("H1", timedelta(seconds=65), timedelta(seconds=2)),
        ("H2", timedelta(seconds=65), None),
        ("H3", timedelta(seconds=90), None),
        ("H4", timedelta(seconds=65), None),
    ]

    with pytest.raises(ValueError, match="tx_wait_min_timeout_secs"):
        AlloraVolConfig(network="testnet", cache_dir=tmp_path / "hl_allora", tx_wait_min_timeout_secs=5.0)


def test_retrying_submit_already_submitted_confirms_hash_and_marks_nonce(tmp_path: Path) -> None:
    import asyncio
    import types
    from hl_quant.apps.allora.submit_guard import _wrap_use_case_transient_retry

    class _AlreadySub(Exception):
        code = 78
        codespace = "emissions"

        def __str__(self) -> str:
            return "cannot update EMA more than once per window"

    class _FakeUseCase:
        async def submit(self, _nonce: int, _seq: object = None) -> Exception:
            return _AlreadySub()

    worker = types.SimpleNamespace(
        address="allo1testworker000000000000000000000",
        submitted_nonces=set(),
        use_case=_FakeUseCase(),
        _ctx=types.SimpleNamespace(is_cancelled=lambda: False),
    )
    cfg = AlloraVolConfig(network="testnet", cache_dir=tmp_path / "hl_allora")
    spec = resolve_topic_specs(["BTC"])[0]
    looked_up: list[tuple[str, int]] = []

    async def _confirm_onchain(addr: str, nonce: int) -> str | None:
        looked_up.append((addr, nonce))
        return "CONFIRMED_HASH_78"

    async def _confirm_tx_hash(_tx_hash: str) -> bool:
        return False

    _wrap_use_case_transient_retry(
        worker,
        spec,
        cfg,
        confirm_onchain_fn=_confirm_onchain,
        confirm_tx_hash_fn=_confirm_tx_hash,
    )
    res = asyncio.run(worker.use_case.submit(12277998, None))
    assert 12277998 in worker.submitted_nonces
    assert looked_up == [("allo1testworker000000000000000000000", 12277998)]
    assert getattr(res, "_hl_confirmed_tx_hash", None) == "CONFIRMED_HASH_78"
    assert getattr(res, "_hl_nonce", None) == 12277998


def test_onchain_rest_failover_duplicate_and_span_delivery_pct(tmp_path: Path) -> None:
    from datetime import datetime, timezone
    import httpx
    from hl_quant.apps.allora.config import DEFAULT_TESTNET_REST_URLS
    from hl_quant.apps.allora.onchain import query_onchain_submissions

    default_cfg = AlloraVolConfig(network="testnet", cache_dir=tmp_path / "hl_allora")
    assert default_cfg.effective_rest_urls == DEFAULT_TESTNET_REST_URLS
    custom_cfg = AlloraVolConfig(network="testnet", cache_dir=tmp_path / "hl_allora", rest_url="https://custom-rest.node/")
    assert custom_cfg.effective_rest_urls == ("https://custom-rest.node",)

    seen_hosts: list[str] = []
    now = datetime(2026, 12, 30, 20, 0, 0, tzinfo=timezone.utc)

    def _make_tx(nonce: int, code: int, txhash: str, raw_log: str = "") -> tuple[dict[str, object], dict[str, object]]:
        return (
            {
                "body": {
                    "messages": [
                        {
                            "@type": "/emissions.v9.InsertWorkerPayloadRequest",
                            "worker_data_bundle": {"topic_id": "79", "nonce": {"block_height": str(nonce)}},
                        }
                    ]
                }
            },
            {
                "code": code,
                "txhash": txhash,
                "timestamp": "2026-12-30T19:30:00Z",
                "raw_log": raw_log,
            },
        )

    # Non-consecutive nonces 1000, 1120, 1300 on 60-block epoch -> 3/6 = 50.0%
    entries = [
        _make_tx(1300, 78, "DUP_HASH", "cannot update EMA more than once per window"),
        _make_tx(1300, 0, "HASH_1300"),
        _make_tx(1120, 0, "HASH_1120"),
        _make_tx(1000, 0, "HASH_1000"),
    ]
    txs_payload = [t for t, _ in entries]
    resps_payload = [r for _, r in entries]
    topic_available = True

    def _handler(req: httpx.Request) -> httpx.Response:
        seen_hosts.append(f"{req.url.host}{req.url.path}")
        if req.url.host == "allora-testnet-api.polkachu.com":
            return httpx.Response(503, text="unavailable")
        if req.url.path == "/emissions/v9/topic/79":
            if not topic_available:
                return httpx.Response(503, text="topic unavailable")
            return httpx.Response(200, json={"topic": {"epoch_length": "60"}})
        return httpx.Response(200, json={"txs": txs_payload, "tx_responses": resps_payload, "total": str(len(entries))})

    spec = resolve_topic_specs(["BTC"])[0]
    with httpx.Client(transport=httpx.MockTransport(_handler)) as http:
        res = query_onchain_submissions(
            default_cfg,
            (spec,),
            hours=2.0,
            worker_addresses={"BTC_15M_VOL": "allo1btcworker"},
            client=http,
            now_utc=now,
        )

    assert seen_hosts == [
        "allora-testnet-api.polkachu.com/cosmos/tx/v1beta1/txs",
        "allora-api.testnet.allora.network/cosmos/tx/v1beta1/txs",
        "allora-api.testnet.allora.network/emissions/v9/topic/79",
    ]
    assert res["rest_url"] == "https://allora-api.testnet.allora.network"
    row = res["topics"][0]
    assert row["confirmed_unique_nonces"] == 3
    assert row["failed_txs"] == 1
    assert row["duplicate_txs"] == 1
    assert row["span_delivery_pct"] == 50.0

    # When epoch_length cannot be queried, span_delivery_pct stays None instead of guessing.
    topic_available = False
    with httpx.Client(transport=httpx.MockTransport(_handler)) as http:
        res_unknown = query_onchain_submissions(
            default_cfg,
            (spec,),
            hours=2.0,
            worker_addresses={"BTC_15M_VOL": "allo1btcworker"},
            client=http,
            now_utc=now,
        )
    assert res_unknown["topics"][0]["span_delivery_pct"] is None
