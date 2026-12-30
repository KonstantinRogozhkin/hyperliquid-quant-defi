"""Training, live inference, and optional 24/7 ``allora-sdk`` worker runner."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

import httpx
import numpy as np
import pandas as pd

from hl_quant.apps.allora.config import ALLORA_API_KEY_ENV_VAR, AlloraTopicSpec, AlloraVolConfig
from hl_quant.apps.allora.data_feed import (
    _df_to_utc_series,
    fetch_binance_funding_series,
    fetch_binance_futures_5m_bundle,
    fetch_binance_spot_1m,
    fetch_deribit_dvol_daily,
)
from hl_quant.apps.allora.features import (
    build_btc_spillover_features,
    build_microstructure_features,
    build_spot_vol_features,
    compute_volatility_target,
)
from hl_quant.apps.allora.model import HybridVolModel, compute_vol_metrics
from hl_quant.apps.allora.onchain import (
    _lookup_confirmed_nonce_onchain as _lookup_confirmed_nonce_onchain,
    _lookup_tx_confirmed_by_hash as _lookup_tx_confirmed_by_hash,
    query_onchain_submissions as query_onchain_submissions,
)
from hl_quant.apps.allora.submit_guard import (
    _STATE_LOCK,
    _attach_submit_meta as _attach_submit_meta,
    _classify_transient_submit_error as _classify_transient_submit_error,
    _is_already_submitted_error,
    _is_submission_window_closed as _is_submission_window_closed,
    _is_transport_failure,
    _is_window_closed_error,
    _record_submission,
    _record_submit_telemetry,
    _to_already_submitted_error as _to_already_submitted_error,
    _to_tx_expired_error as _to_tx_expired_error,
    _wrap_tx_manager_wait_timeout,
    _wrap_use_case_transient_retry,
)
from hl_quant.common.degradation import note_degraded
from hl_quant.common.env import env_str
from hl_quant.common.io import read_json_safe, write_json_atomic

logger = logging.getLogger("hl_quant.apps.allora.worker")
_BTC_CACHE_LOCK = threading.Lock()


def _model_paths(cfg: AlloraVolConfig, spec: AlloraTopicSpec) -> tuple[Path, Path]:
    models_dir = cfg.cache_dir / "models"
    return models_dir / f"{spec.name}.pkl", models_dir / f"{spec.name}.json"


def _data_paths(cfg: AlloraVolConfig, spec: AlloraTopicSpec) -> tuple[Path, Path]:
    data_dir = cfg.cache_dir / "data"
    return data_dir / f"{spec.binance_symbol}_spot_1m.parquet", data_dir


def _load_cached_data(
    spec: AlloraTopicSpec,
    cfg: AlloraVolConfig,
    *,
    refresh_data: bool,
    spot_days: int,
    micro_days: int,
    client: httpx.Client | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    spot_path, data_dir = _data_paths(cfg, spec)
    if refresh_data or not spot_path.is_file():
        if spec.binance_symbol == "BTCUSDT":
            with _BTC_CACHE_LOCK:
                spot_df = fetch_binance_spot_1m(
                    spec.binance_symbol,
                    cache_path=spot_path,
                    lookback_days=spot_days,
                    retain_days=cfg.lookback_days,
                    client=client,
                )
        else:
            spot_df = fetch_binance_spot_1m(
                spec.binance_symbol,
                cache_path=spot_path,
                lookback_days=spot_days,
                retain_days=cfg.lookback_days,
                client=client,
            )
        perp_5m, oi_5m, taker_5m = fetch_binance_futures_5m_bundle(
            spec.binance_symbol,
            cache_dir=data_dir,
            lookback_days=micro_days,
            retain_days=cfg.micro_lookback_days,
            client=client,
        )
        return spot_df, perp_5m, oi_5m, taker_5m

    spot_df = pd.read_parquet(spot_path)

    def _opt(name: str) -> pd.DataFrame:
        p = data_dir / f"{spec.binance_symbol}_{name}.parquet"
        if not p.is_file():
            return pd.DataFrame()
        try:
            return pd.read_parquet(p)
        except (OSError, ValueError) as exc:
            note_degraded(__name__, f"read_cached_{p.name}", exc)
            return pd.DataFrame()

    return spot_df, _opt("perp_5m"), _opt("oi_5m"), _opt("taker_5m")


def _load_btc_spot_1m(
    cfg: AlloraVolConfig,
    *,
    refresh_data: bool,
    spot_days: int,
    client: httpx.Client | None,
) -> pd.DataFrame | None:
    btc_path = cfg.cache_dir / "data" / "BTCUSDT_spot_1m.parquet"
    try:
        with _BTC_CACHE_LOCK:
            if refresh_data or not btc_path.is_file():
                return fetch_binance_spot_1m(
                    "BTCUSDT",
                    cache_path=btc_path,
                    lookback_days=spot_days,
                    retain_days=cfg.lookback_days,
                    client=client,
                )
            return pd.read_parquet(btc_path)
    except (httpx.HTTPError, OSError, ValueError) as exc:
        note_degraded(__name__, "load_btc_spillover_spot_1m", exc)
        return None


def _load_dvol_and_funding(
    spec: AlloraTopicSpec,
    cfg: AlloraVolConfig,
    *,
    refresh_data: bool,
    lookback_days: int,
    client: httpx.Client | None,
) -> tuple[pd.Series, pd.Series]:
    """Load strictly causal daily DVOL (ETH->ETH, others->BTC) and Binance funding series."""
    data_dir = cfg.cache_dir / "data"
    dvol_ccy = "ETH" if spec.asset == "ETH" else "BTC"
    dvol_path = data_dir / f"{dvol_ccy}_dvol_1d.parquet"
    fund_path = data_dir / f"{spec.binance_symbol}_funding_1h.parquet"

    dvol_series = pd.Series(dtype=np.float64)
    if refresh_data or not dvol_path.is_file():
        if dvol_ccy == "BTC":
            with _BTC_CACHE_LOCK:
                dvol_series = fetch_deribit_dvol_daily(
                    dvol_ccy,
                    cache_path=dvol_path,
                    lookback_days=lookback_days,
                    retain_days=cfg.lookback_days,
                    client=client,
                )
        else:
            dvol_series = fetch_deribit_dvol_daily(
                dvol_ccy,
                cache_path=dvol_path,
                lookback_days=lookback_days,
                retain_days=cfg.lookback_days,
                client=client,
            )
    else:
        try:
            dvol_series = _df_to_utc_series(pd.read_parquet(dvol_path), "dvol", floor_freq="D")
        except (OSError, ValueError) as exc:
            note_degraded(__name__, f"read_cached_dvol_{dvol_ccy}", exc)

    fund_series = pd.Series(dtype=np.float64)
    if refresh_data or not fund_path.is_file():
        fund_series = fetch_binance_funding_series(
            spec.binance_symbol,
            cache_path=fund_path,
            lookback_days=lookback_days,
            retain_days=cfg.lookback_days,
            client=client,
        )
    else:
        try:
            fund_series = _df_to_utc_series(pd.read_parquet(fund_path), "funding_rate", floor_freq="h")
        except (OSError, ValueError) as exc:
            note_degraded(__name__, f"read_cached_funding_{spec.binance_symbol}", exc)

    return dvol_series, fund_series


def _update_state(cfg: AlloraVolConfig, spec: AlloraTopicSpec, entry: dict[str, Any]) -> None:
    state_path = cfg.cache_dir / "state.json"
    with _STATE_LOCK:
        existing = read_json_safe(state_path)
        state: dict[str, Any] = existing if isinstance(existing, dict) else {"network": cfg.network, "topics": {}}
        topics = state.get("topics")
        topics_map: dict[str, Any] = topics if isinstance(topics, dict) else {}
        raw_prev = topics_map.get(spec.name)
        prev_entry: dict[str, Any] = dict(raw_prev) if isinstance(raw_prev, dict) else {}
        topics_map[spec.name] = {**prev_entry, **entry}
        state["network"] = cfg.network
        state["updated_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        state["topics"] = topics_map
        write_json_atomic(state_path, state)


def _ensure_wallet_file(wallet_path: Path) -> str:
    try:
        from cosmpy.aerial.wallet import LocalWallet  # type: ignore[import-not-found]
        from cosmpy.mnemonic import generate_mnemonic  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Optional dependency 'allora-sdk' is not installed. Install with: uv sync --extra allora"
        ) from exc

    wallet_path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(wallet_path.parent, 0o700)
    if wallet_path.is_file():
        os.chmod(wallet_path, 0o600)
        mnemonic = wallet_path.read_text(encoding="utf-8").strip()
        if not mnemonic:
            raise ValueError(f"Allora wallet mnemonic file is empty: {wallet_path}")
    else:
        mnemonic = generate_mnemonic().strip()
        try:
            fd = os.open(wallet_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            os.chmod(wallet_path, 0o600)
            mnemonic = wallet_path.read_text(encoding="utf-8").strip()
            if not mnemonic:
                raise ValueError(f"Allora wallet mnemonic file is empty: {wallet_path}") from None
        else:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(mnemonic + "\n")

    return str(LocalWallet.from_mnemonic(mnemonic, "allo").address())


def _ensure_worker_wallet(cfg: AlloraVolConfig) -> tuple[Path, str]:
    wallet_path = cfg.wallet_path
    address = _ensure_wallet_file(wallet_path)
    state_path = cfg.cache_dir / "state.json"
    with _STATE_LOCK:
        existing = read_json_safe(state_path)
        state: dict[str, Any] = existing if isinstance(existing, dict) else {"network": cfg.network, "topics": {}}
        state["network"] = cfg.network
        state["worker_address"] = address
        state["updated_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        write_json_atomic(state_path, state)
    return wallet_path, address


def _ensure_topic_wallets(
    cfg: AlloraVolConfig,
    specs: tuple[AlloraTopicSpec, ...],
) -> dict[str, tuple[Path, str]]:
    """Create or load one isolated wallet per topic so accounts never collide on sequence."""
    wallets: dict[str, tuple[Path, str]] = {}
    for spec in specs:
        path = cfg.topic_wallet_path(spec)
        wallets[spec.name] = (path, _ensure_wallet_file(path))

    primary_address = _ensure_wallet_file(cfg.wallet_path)
    state_path = cfg.cache_dir / "state.json"
    with _STATE_LOCK:
        existing = read_json_safe(state_path)
        state: dict[str, Any] = existing if isinstance(existing, dict) else {"network": cfg.network, "topics": {}}
        raw_topics = state.get("topics")
        topics_map: dict[str, Any] = dict(raw_topics) if isinstance(raw_topics, dict) else {}
        for spec in specs:
            raw_entry = topics_map.get(spec.name)
            entry: dict[str, Any] = dict(raw_entry) if isinstance(raw_entry, dict) else {}
            entry["worker_address"] = wallets[spec.name][1]
            topics_map[spec.name] = entry
        state["network"] = cfg.network
        state["worker_address"] = primary_address
        state["worker_addresses"] = {name: addr for name, (_p, addr) in wallets.items()}
        state["topics"] = topics_map
        state["updated_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        write_json_atomic(state_path, state)
    return wallets


_MIN_TOPIC_BALANCE_UALLO = 10_000_000_000_000_000  # 0.01 ALLO
_TOPIC_TOPUP_UALLO = 150_000_000_000_000_000  # 0.15 ALLO
_PRIMARY_RESERVE_UALLO = 100_000_000_000_000_000  # 0.10 ALLO


async def _fund_topic_wallets_if_needed(
    cfg: AlloraVolConfig,
    primary_path: Path,
    topic_wallets: dict[str, tuple[Path, str]],
) -> None:
    """Distribute testnet ALLO from the primary wallet to unfunded secondary topic wallets."""
    if cfg.network != "testnet":
        return
    secondary = [(name, addr) for name, (path, addr) in topic_wallets.items() if path != primary_path]
    if not secondary:
        return
    try:
        from allora_sdk import AlloraNetworkConfig, AlloraWalletConfig  # type: ignore[import-not-found]
        from allora_sdk.rpc_client.client import AlloraRPCClient  # type: ignore[import-not-found]
        from allora_sdk.rpc_client.client_bank import SendOutput  # type: ignore[import-not-found]
        from allora_sdk.rpc_client.protos.cosmos.bank.v1beta1 import (  # type: ignore[import-not-found]
            QueryBalanceRequest,
        )
        from allora_sdk.rpc_client.tx_manager import FeeTier  # type: ignore[import-not-found]
    except ImportError as exc:
        note_degraded(__name__, "import_allora_funding", exc)
        return

    client = AlloraRPCClient(
        wallet=AlloraWalletConfig(mnemonic_file=str(primary_path)),
        network=AlloraNetworkConfig.testnet(),
    )
    try:
        primary_addr = str(client.tx_manager.wallet.address()) if client.tx_manager else ""
        if not primary_addr:
            return
        outputs: list[Any] = []
        funded_names: list[str] = []
        for name, addr in secondary:
            resp = await client.bank.query.balance(QueryBalanceRequest(address=addr, denom="uallo"))
            bal_obj = getattr(resp, "balance", None)
            bal_amount = getattr(bal_obj, "amount", None) if bal_obj is not None else None
            bal = int(bal_amount) if bal_amount else 0
            if bal < _MIN_TOPIC_BALANCE_UALLO:
                outputs.append(SendOutput(to_addr=addr, amount_uallo=str(_TOPIC_TOPUP_UALLO)))
                funded_names.append(f"{name}:{addr}")
        if not outputs:
            return
        p_resp = await client.bank.query.balance(QueryBalanceRequest(address=primary_addr, denom="uallo"))
        p_bal_obj = getattr(p_resp, "balance", None)
        p_bal_amount = getattr(p_bal_obj, "amount", None) if p_bal_obj is not None else None
        p_bal = int(p_bal_amount) if p_bal_amount else 0
        needed = len(outputs) * _TOPIC_TOPUP_UALLO + _PRIMARY_RESERVE_UALLO
        if p_bal < needed:
            logger.warning(
                "Primary wallet balance too low to fund secondary topic wallets: balance=%d needed=%d",
                p_bal,
                needed,
            )
            return
        pending = await client.bank.tx.send(outputs, fee_tier=FeeTier.PRIORITY)
        tx_resp = await pending.wait()
        logger.info(
            "Funded %d secondary Allora topic wallet(s) (%s) txhash=%s",
            len(funded_names),
            ", ".join(funded_names),
            getattr(tx_resp, "txhash", None),
        )
    except Exception as exc:  # noqa: BLE001
        note_degraded(__name__, "fund_secondary_wallets", exc)
        logger.warning("Failed to auto-fund secondary Allora topic wallets: %s", exc)
    finally:
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            res = close_fn()
            if asyncio.iscoroutine(res):
                await res


def train_topic_model(
    spec: AlloraTopicSpec,
    cfg: AlloraVolConfig,
    *,
    refresh_data: bool = True,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Train and save a purged-validated ``HybridVolModel`` for one 15m volatility topic."""
    spot_df, perp_5m, oi_5m, taker_5m = _load_cached_data(
        spec,
        cfg,
        refresh_data=refresh_data,
        spot_days=cfg.lookback_days,
        micro_days=cfg.micro_lookback_days,
        client=client,
    )
    if spot_df.empty:
        raise ValueError(f"No 1m spot data available for {spec.name}")

    dvol_daily, funding_1h = _load_dvol_and_funding(
        spec,
        cfg,
        refresh_data=refresh_data,
        lookback_days=cfg.lookback_days,
        client=client,
    )
    spot_feats = build_spot_vol_features(spot_df, dvol_daily=dvol_daily, funding_1h=funding_1h)
    if spec.use_btc_spillover:
        btc_df = _load_btc_spot_1m(cfg, refresh_data=refresh_data, spot_days=cfg.lookback_days, client=client)
        spot_feats = pd.concat([spot_feats, build_btc_spillover_features(spot_df, btc_df)], axis=1)
    micro_feats = build_microstructure_features(spot_df, perp_5m=perp_5m, oi_5m=oi_5m, taker_5m=taker_5m)
    target = compute_volatility_target(spot_df["close"], horizon_bars=spec.horizon_minutes)

    stride = max(1, cfg.stride_minutes)
    idx = np.arange(0, len(spot_df), stride)
    Xs_all = spot_feats.iloc[idx].to_numpy(dtype=np.float64)
    Xm_all = micro_feats.iloc[idx].to_numpy(dtype=np.float64)
    y_all = target.iloc[idx].to_numpy(dtype=np.float64)
    valid = np.isfinite(y_all) & (y_all > 0.0) & np.all(np.isfinite(Xs_all), axis=1) & np.all(np.isfinite(Xm_all), axis=1)
    Xs_v, Xm_v, y_v = Xs_all[valid], Xm_all[valid], y_all[valid]
    if len(y_v) < 200:
        raise ValueError(f"Insufficient valid samples for {spec.name}: {len(y_v)}")

    # Strict purged holdout split for honest OOS metrics before full-data refit.
    # When futures microstructure only covers the recent tail (e.g. 29d inside a 365d window),
    # hold out the final fraction of that covered window so OOS metrics test nonzero micro features.
    purge_steps = max(1, math.ceil(cfg.purge_minutes / stride))
    split = int(len(y_v) * (1.0 - cfg.val_fraction))
    tr_end = max(100, split - purge_steps)
    micro_active = np.any(Xm_v != 0.0, axis=1)
    n_micro = int(micro_active.sum())
    if n_micro >= 200 and int(micro_active[:tr_end].sum()) < min(500, n_micro // 2):
        val_len = max(50, int(n_micro * cfg.val_fraction))
        split = max(100 + purge_steps, len(y_v) - val_len)
        tr_end = max(100, split - purge_steps)
    val_model = HybridVolModel(
        spot_cols=list(spot_feats.columns),
        micro_cols=list(micro_feats.columns),
        ridge_weight=cfg.ridge_weight,
        ridge_alpha=cfg.ridge_alpha,
        min_vol_floor=cfg.min_vol_floor,
        cal_purge_steps=purge_steps,
    ).fit(Xs_v[:tr_end], Xm_v[:tr_end], y_v[:tr_end])
    val_pred = val_model.predict(Xs_v[split:], Xm_v[split:])
    oos_metrics = compute_vol_metrics(y_v[split:], val_pred)

    prod_model = HybridVolModel(
        spot_cols=list(spot_feats.columns),
        micro_cols=list(micro_feats.columns),
        ridge_weight=cfg.ridge_weight,
        ridge_alpha=cfg.ridge_alpha,
        min_vol_floor=cfg.min_vol_floor,
        cal_purge_steps=purge_steps,
    ).fit(Xs_v, Xm_v, y_v)
    pkl_path, meta_path = _model_paths(cfg, spec)
    prod_model.save(pkl_path)

    meta: dict[str, Any] = {
        "topic_name": spec.name,
        "asset": spec.asset,
        "topic_id": spec.topic_id_for(cfg.network),
        "network": cfg.network,
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "trained_at_epoch": time.time(),
        "n_train_samples": int(len(y_v)),
        "n_spot_features": int(len(spot_feats.columns)),
        "n_micro_features": int(len(micro_feats.columns)),
        "ridge_weight": cfg.ridge_weight,
        "has_perp_5m": not perp_5m.empty,
        "has_oi_5m": not oi_5m.empty,
        "has_taker_5m": not taker_5m.empty,
        "nonlinear_backend": prod_model.nonlinear_backend_,
        "cal_power": round(prod_model.cal_power_, 4),
        "cal_scale": round(prod_model.cal_scale_, 4),
        "use_btc_spillover": spec.use_btc_spillover,
        "oos_metrics": oos_metrics,
        "model_path": str(pkl_path),
    }
    write_json_atomic(meta_path, meta)
    return meta


def predict_topic_once(
    spec: AlloraTopicSpec,
    cfg: AlloraVolConfig,
    *,
    refresh_data: bool = True,
    auto_train: bool = True,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Produce one live 15m volatility prediction and update ``<cache_dir>/state.json``."""
    pkl_path, meta_path = _model_paths(cfg, spec)
    meta = read_json_safe(meta_path) if meta_path.is_file() else None
    stale_model = (
        not pkl_path.is_file()
        or not isinstance(meta, dict)
        or (time.time() - float(meta.get("trained_at_epoch") or 0.0)) > cfg.retrain_hours * 3600.0
    )
    trained_now = False
    if stale_model:
        if not auto_train:
            raise FileNotFoundError(f"Model missing or stale for {spec.name}: {pkl_path}")
        meta = train_topic_model(spec, cfg, refresh_data=refresh_data, client=client)
        trained_now = True

    infer_refresh = refresh_data and not trained_now
    model = HybridVolModel.load(pkl_path)
    spot_df, perp_5m, oi_5m, taker_5m = _load_cached_data(
        spec,
        cfg,
        refresh_data=infer_refresh,
        spot_days=cfg.inference_lookback_days,
        micro_days=cfg.inference_lookback_days,
        client=client,
    )
    if spot_df.empty:
        raise ValueError(f"No 1m spot bars available for inference on {spec.name}")

    dvol_daily, funding_1h = _load_dvol_and_funding(
        spec,
        cfg,
        refresh_data=infer_refresh,
        lookback_days=max(cfg.inference_lookback_days, 7),
        client=client,
    )
    spot_feats = build_spot_vol_features(spot_df, dvol_daily=dvol_daily, funding_1h=funding_1h)
    if spec.use_btc_spillover:
        btc_df = _load_btc_spot_1m(
            cfg,
            refresh_data=infer_refresh,
            spot_days=cfg.inference_lookback_days,
            client=client,
        )
        spot_feats = pd.concat([spot_feats, build_btc_spillover_features(spot_df, btc_df)], axis=1)
    micro_feats = build_microstructure_features(spot_df, perp_5m=perp_5m, oi_5m=oi_5m, taker_5m=taker_5m)
    xs_last = spot_feats.reindex(columns=model.spot_cols, fill_value=0.0).iloc[[-1]].to_numpy(dtype=np.float64)
    xm_last = micro_feats.reindex(columns=model.micro_cols, fill_value=0.0).iloc[[-1]].to_numpy(dtype=np.float64)
    pred = float(model.predict(xs_last, xm_last)[0])
    if not (math.isfinite(pred) and pred > 0.0):
        raise ValueError(f"Invalid volatility prediction for {spec.name}: {pred!r}")

    as_of_ms = int(spot_df["open_ms"].iloc[-1])
    oos = (meta or {}).get("oos_metrics") if isinstance(meta, dict) else {}
    entry: dict[str, Any] = {
        "topic_name": spec.name,
        "asset": spec.asset,
        "topic_id": spec.topic_id_for(cfg.network),
        "network": cfg.network,
        "pred_15m_vol": round(pred, 8),
        "as_of_ms": as_of_ms,
        "predicted_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_r2_oos": (oos or {}).get("r2"),
        "model_qlike_oos": (oos or {}).get("qlike"),
        "model_composite_oos": (oos or {}).get("composite_score"),
    }
    _update_state(cfg, spec, entry)
    return entry


def load_allora_status(cfg: AlloraVolConfig, specs: tuple[AlloraTopicSpec, ...]) -> dict[str, Any]:
    """Read local status snapshot without making network calls or touching secrets."""
    state = read_json_safe(cfg.cache_dir / "state.json")
    raw_topics = state.get("topics") if isinstance(state, dict) else None
    topics_state: dict[str, Any] = raw_topics if isinstance(raw_topics, dict) else {}
    rows: list[dict[str, Any]] = []
    for spec in specs:
        pkl_path, meta_path = _model_paths(cfg, spec)
        meta = read_json_safe(meta_path) if meta_path.is_file() else None
        rows.append(
            {
                "name": spec.name,
                "asset": spec.asset,
                "topic_id": spec.topic_id_for(cfg.network),
                "network": cfg.network,
                "model_ready": pkl_path.is_file(),
                "nonlinear_backend": (meta or {}).get("nonlinear_backend") if isinstance(meta, dict) else None,
                "oos_metrics": (meta or {}).get("oos_metrics") if isinstance(meta, dict) else None,
                "latest_prediction": topics_state.get(spec.name),
            }
        )
    return {
        "network": cfg.network,
        "cache_dir": str(cfg.cache_dir),
        "has_api_key": bool(env_str(ALLORA_API_KEY_ENV_VAR, "").strip()),
        "wallet_ready": cfg.wallet_path.is_file(),
        "worker_address": state.get("worker_address") if isinstance(state, dict) else None,
        "worker_addresses": state.get("worker_addresses") if isinstance(state, dict) else None,
        "topics": rows,
    }


def _build_sdk_network_config(
    cfg: AlloraVolConfig,
    network_cfg_cls: Any,
    active_grpc_url: str | None,
) -> Any:
    """Build ``AlloraNetworkConfig`` for one worker attempt and apply ``query_timeout_secs``."""
    net_kwargs: dict[str, Any] = {
        "congestion_aware_fees": cfg.congestion_aware_fees,
        "gas_price_cache_ttl_secs": cfg.gas_price_cache_ttl_secs,
        "grpc_max_connection_age_secs": cfg.grpc_max_connection_age_secs,
        "grpc_drain_window_secs": cfg.grpc_drain_window_secs,
    }
    if active_grpc_url:
        net_kwargs["url"] = active_grpc_url
    if cfg.websocket_url:
        net_kwargs["websocket_url"] = cfg.websocket_url
    network_cfg = (
        network_cfg_cls.testnet(**net_kwargs)
        if cfg.network == "testnet"
        else network_cfg_cls.mainnet(**net_kwargs)
    )
    if not isinstance(network_cfg, str):
        try:
            network_cfg.query_timeout_secs = cfg.query_timeout_secs
        except (AttributeError, TypeError) as exc:
            note_degraded(__name__, "set_query_timeout_secs", exc)
    return network_cfg


async def _close_worker_client(worker: Any, spec_name: str) -> None:
    """Close ``worker.client`` cleanly whether ``close()`` is sync or async."""
    worker_client = getattr(worker, "client", None)
    close_fn = getattr(worker_client, "close", None)
    if not callable(close_fn):
        return
    try:
        close_res = close_fn()
        if asyncio.iscoroutine(close_res):
            await close_res
    except Exception as close_exc:  # noqa: BLE001
        note_degraded(__name__, f"close_worker_client_{spec_name}", close_exc)


async def _run_sdk_topic_worker(
    spec: AlloraTopicSpec,
    cfg: AlloraVolConfig,
    *,
    wallet_path: Path,
    api_key: str,
    submission_lock: asyncio.Lock,
    show_banner: bool = False,
    start_delay_s: float = 0.0,
    retry_delay_s: float = 15.0,
    max_retries: int | None = None,
) -> None:
    try:
        from allora_sdk import (  # type: ignore[import-not-found]
            AlloraNetworkConfig,
            AlloraWalletConfig,
            AlloraWorker,
        )
        from allora_sdk.rpc_client.tx_manager import FeeTier, TxError  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Optional dependency 'allora-sdk' is not installed. Install with: uv sync --extra allora"
        ) from exc

    retryable_list: list[type[BaseException]] = [RuntimeError, OSError, TimeoutError, TxError]
    try:
        from grpclib.exceptions import GRPCError  # type: ignore[import-not-found]

        retryable_list.append(GRPCError)
    except ImportError as exc:
        note_degraded(__name__, "import_grpc_error", exc)
    retryable = tuple(retryable_list)

    sanity_check_cfg: Any = None
    try:
        from allora_sdk.worker.inferer import SanityCheckConfig  # type: ignore[import-not-found]

        sanity_check_cfg = SanityCheckConfig(enabled=cfg.sanity_check_enabled)
    except (ImportError, TypeError) as exc:
        note_degraded(__name__, "import_sanity_check_config", exc)

    if start_delay_s > 0.0:
        await asyncio.sleep(start_delay_s)

    grpc_urls = cfg.effective_grpc_urls
    grpc_idx = 0
    wallet_cfg = AlloraWalletConfig(mnemonic_file=str(wallet_path))
    topic_id = spec.topic_id_for(cfg.network)

    cached_pred: dict[str, Any] = {"nonce": None, "pred": None, "ts": 0.0}

    async def _run_model(context: Any) -> float:
        req_nonce = getattr(context, "nonce", None)
        now_mono = time.monotonic()
        if (
            req_nonce is not None
            and cached_pred["nonce"] == req_nonce
            and cached_pred["pred"] is not None
            and (now_mono - float(cached_pred["ts"])) < 180.0
        ):
            return float(cached_pred["pred"])
        res = await asyncio.to_thread(predict_topic_once, spec, cfg, refresh_data=True, auto_train=True)
        pred_val = float(res["pred_15m_vol"])
        if req_nonce is not None:
            cached_pred["nonce"] = req_nonce
            cached_pred["pred"] = pred_val
            cached_pred["ts"] = time.monotonic()
        return pred_val

    attempts = 0
    while True:
        worker: Any = None
        failover_restart = False
        consecutive_transport_failures = 0
        active_grpc_url = grpc_urls[grpc_idx % len(grpc_urls)] if grpc_urls else None
        network_cfg = _build_sdk_network_config(cfg, AlloraNetworkConfig, active_grpc_url)

        try:
            # Share one asyncio.Lock across topic workers using the same wallet to avoid sequence collisions.
            worker = AlloraWorker.inferer(
                topic_id=topic_id,
                network=network_cfg,
                wallet=wallet_cfg,
                api_key=api_key,
                fee_tier=FeeTier.PRIORITY,
                polling_interval=cfg.polling_interval_secs,
                simulate_gas_from_start=cfg.simulate_gas_from_start,
                base_gas=cfg.base_gas,
                gas_adjustment=cfg.gas_adjustment,
                account_sequence_retry_delay=cfg.account_sequence_retry_delay_secs,
                sanity_check=sanity_check_cfg,
                run=_run_model,
                lock=submission_lock,
                show_banner=(show_banner and attempts == 0),
            )
            _wrap_use_case_transient_retry(worker, spec, cfg)
            _wrap_tx_manager_wait_timeout(worker, cfg)
            logger.info(
                "Starting Allora worker %s (network=%s topic_id=%d grpc=%s)",
                spec.name, cfg.network, topic_id, active_grpc_url or "sdk-default",
            )
            async for result in worker.run():
                if isinstance(result, Exception):
                    nonce = getattr(result, "nonce", None) or getattr(result, "_hl_nonce", None)
                    if _is_already_submitted_error(result):
                        consecutive_transport_failures = 0
                        confirmed_tx_hash = getattr(result, "_hl_confirmed_tx_hash", None)
                        if confirmed_tx_hash:
                            _record_submission(cfg, spec, tx_hash=str(confirmed_tx_hash), nonce=nonce)
                            logger.info(
                                "Confirmed on-chain submission %s topic_id=%d nonce=%s tx_hash=%s",
                                spec.name, topic_id, nonce, confirmed_tx_hash,
                            )
                        else:
                            _record_submit_telemetry(cfg, spec, event="already_submitted", nonce=nonce)
                            logger.info(
                                "Already submitted on-chain %s topic_id=%d nonce=%s",
                                spec.name, topic_id, nonce,
                            )
                    elif _is_window_closed_error(result):
                        _record_submit_telemetry(cfg, spec, event="expired", nonce=nonce)
                        logger.info(
                            "Submission window expired %s topic_id=%d nonce=%s: %s",
                            spec.name, topic_id, nonce, result,
                        )
                    else:
                        note_degraded(__name__, f"sdk_worker_{spec.name}", result)
                        _record_submit_telemetry(cfg, spec, event="error", error=str(result))
                        logger.warning("Allora worker error %s topic_id=%d: %s", spec.name, topic_id, result)
                        if _is_transport_failure(result):
                            consecutive_transport_failures += 1
                            if consecutive_transport_failures >= 2 and len(grpc_urls) > 1:
                                next_url = grpc_urls[(grpc_idx + 1) % len(grpc_urls)]
                                logger.warning(
                                    "Failing over gRPC endpoint for %s topic_id=%d after %d transport failures: %s -> %s",
                                    spec.name, topic_id, consecutive_transport_failures, active_grpc_url, next_url,
                                )
                                stop_fn = getattr(worker, "stop", None)
                                if callable(stop_fn):
                                    stop_res = stop_fn()
                                    if asyncio.iscoroutine(stop_res):
                                        await stop_res
                                grpc_idx = (grpc_idx + 1) % len(grpc_urls)
                                failover_restart = True
                                break
                else:
                    consecutive_transport_failures = 0
                    tx_result = getattr(result, "tx_result", None)
                    tx_hash = getattr(result, "tx_hash", None) or getattr(tx_result, "txhash", None)
                    nonce = (
                        getattr(result, "nonce", None)
                        or getattr(result, "_hl_nonce", None)
                        or getattr(tx_result, "height", None)
                    )
                    _record_submission(cfg, spec, tx_hash=tx_hash, nonce=nonce)
                    logger.info("Submitted %s topic_id=%d nonce=%s tx_hash=%s", spec.name, topic_id, nonce, tx_hash)
            if failover_restart:
                attempts += 1
                if max_retries is not None and attempts >= max_retries:
                    return
                continue
            return
        except retryable as exc:
            attempts += 1
            if _is_transport_failure(exc) and len(grpc_urls) > 1:
                grpc_idx = (grpc_idx + 1) % len(grpc_urls)
            note_degraded(__name__, f"sdk_worker_restart_{spec.name}", exc)
            logger.warning(
                "Allora worker %s topic_id=%d failed (attempt=%d): %s; retrying in %.1fs",
                spec.name, topic_id, attempts, exc, retry_delay_s,
            )
            if max_retries is not None and attempts >= max_retries:
                raise
            await asyncio.sleep(retry_delay_s)
        finally:
            if worker is not None:
                await _close_worker_client(worker, spec.name)


def run_allora_vol_workers(
    specs: tuple[AlloraTopicSpec, ...],
    cfg: AlloraVolConfig,
    *,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Run dry-run predictions or live 24/7 ``allora-sdk`` inference workers."""
    if dry_run:
        preds = [predict_topic_once(spec, cfg, refresh_data=True, auto_train=True) for spec in specs]
        return {"mode": "dry_run", "network": cfg.network, "predictions": preds}

    api_key = env_str(ALLORA_API_KEY_ENV_VAR, "").strip()
    if not api_key:
        raise RuntimeError(f"Missing {ALLORA_API_KEY_ENV_VAR} in environment for live Allora worker mode.")

    topic_wallets = _ensure_topic_wallets(cfg, specs)
    primary_path = cfg.wallet_path
    worker_address = _ensure_wallet_file(primary_path)
    logger.info(
        "Allora worker wallets ready: primary=%s network=%s wallets=%s",
        worker_address,
        cfg.network,
        {name: addr for name, (_p, addr) in topic_wallets.items()},
    )

    async def _runner() -> None:
        await _fund_topic_wallets_if_needed(cfg, primary_path, topic_wallets)
        await asyncio.gather(
            *(
                _run_sdk_topic_worker(
                    spec,
                    cfg,
                    wallet_path=topic_wallets[spec.name][0],
                    api_key=api_key,
                    submission_lock=asyncio.Lock(),
                    show_banner=(idx == 0),
                    start_delay_s=idx * 3.0,
                )
                for idx, spec in enumerate(specs)
            )
        )

    asyncio.run(_runner())
    return {
        "mode": "live",
        "network": cfg.network,
        "worker_address": worker_address,
        "worker_addresses": {name: addr for name, (_p, addr) in topic_wallets.items()},
        "topics": [s.name for s in specs],
    }
