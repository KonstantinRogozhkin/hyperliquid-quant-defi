"""Training, live inference, and optional 24/7 ``allora-sdk`` worker runner."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
import math
import os
from pathlib import Path
import random
import threading
import time
from typing import Any, Awaitable, Callable, cast

import httpx
import numpy as np
import pandas as pd

from hl_quant.apps.allora.config import ALLORA_API_KEY_ENV_VAR, AlloraTopicSpec, AlloraVolConfig
from hl_quant.apps.allora.data_feed import fetch_binance_futures_5m_bundle, fetch_binance_spot_1m
from hl_quant.apps.allora.features import (
    build_btc_spillover_features,
    build_microstructure_features,
    build_spot_vol_features,
    compute_volatility_target,
)
from hl_quant.apps.allora.model import HybridVolModel, compute_vol_metrics
from hl_quant.apps.allora.onchain import (
    _lookup_confirmed_nonce_onchain,
    query_onchain_submissions as query_onchain_submissions,
)
from hl_quant.common.degradation import note_degraded
from hl_quant.common.env import env_str
from hl_quant.common.io import read_json_safe, write_json_atomic

logger = logging.getLogger("hl_quant.apps.allora.worker")
_STATE_LOCK = threading.Lock()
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


def _record_submit_telemetry(
    cfg: AlloraVolConfig,
    spec: AlloraTopicSpec,
    *,
    event: str,
    tx_hash: str | None = None,
    nonce: int | None = None,
    reason: str | None = None,
    error: str | None = None,
) -> None:
    """Persist submission and transient-retry counters in ``state.json`` under ``_STATE_LOCK``."""
    state_path = cfg.cache_dir / "state.json"
    with _STATE_LOCK:
        existing = read_json_safe(state_path)
        state: dict[str, Any] = existing if isinstance(existing, dict) else {"network": cfg.network, "topics": {}}
        topics = state.get("topics")
        topics_map: dict[str, Any] = topics if isinstance(topics, dict) else {}
        raw_entry = topics_map.get(spec.name)
        entry: dict[str, Any] = dict(raw_entry) if isinstance(raw_entry, dict) else {}
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        if event == "submitted":
            if tx_hash is not None:
                entry["last_tx_hash"] = str(tx_hash)
            if nonce is not None:
                entry["last_nonce"] = int(nonce)
            entry["last_submitted_at_utc"] = now_utc
            entry["submissions_count"] = int(entry.get("submissions_count") or 0) + 1
        elif event == "already_submitted":
            if nonce is not None:
                entry["last_nonce"] = int(nonce)
            entry["last_already_submitted_at_utc"] = now_utc
            entry["already_submitted_count"] = int(entry.get("already_submitted_count") or 0) + 1
        elif event == "transient_retry":
            entry["transient_retry_count"] = int(entry.get("transient_retry_count") or 0) + 1
            if reason is not None:
                entry["last_transient_reason"] = reason
            entry["last_transient_at_utc"] = now_utc
        elif event == "transient_recovered":
            entry["transient_recovered_count"] = int(entry.get("transient_recovered_count") or 0) + 1
            if reason is not None:
                entry["last_transient_reason"] = reason
        elif event == "transient_exhausted":
            entry["transient_exhausted_count"] = int(entry.get("transient_exhausted_count") or 0) + 1
            if reason is not None:
                entry["last_transient_reason"] = reason
            if error is not None:
                entry["last_error"] = error
        elif event == "error":
            if error is not None:
                entry["last_error"] = error
            entry["error_count"] = int(entry.get("error_count") or 0) + 1
            entry["last_error_at_utc"] = now_utc

        topics_map[spec.name] = entry
        state["network"] = cfg.network
        state["updated_at_utc"] = now_utc
        state["topics"] = topics_map
        write_json_atomic(state_path, state)


def _record_submission(
    cfg: AlloraVolConfig,
    spec: AlloraTopicSpec,
    *,
    tx_hash: str | None,
    nonce: int | None,
) -> None:
    _record_submit_telemetry(cfg, spec, event="submitted", tx_hash=tx_hash, nonce=nonce)


def _is_already_submitted_error(result: Any) -> bool:
    """Return True when the chain rejected a duplicate submission for this window."""
    if not isinstance(result, Exception):
        return False
    if type(result).__name__ == "AlreadySubmittedError":
        return True
    msg = str(result).lower()
    return "already submitted" in msg or "cannot update ema more than once per window" in msg


def _is_window_closed_error(result: Any) -> bool:
    """Return True when the submission window has already closed for this nonce."""
    if not isinstance(result, Exception):
        return False
    if type(result).__name__ == "TxExpiredError":
        return True
    msg = str(result).lower()
    return "timeout height" in msg and "closed" in msg


def _attach_submit_meta(
    obj: Any,
    *,
    nonce: int | None = None,
    confirmed_tx_hash: str | None = None,
) -> None:
    """Safely attach epoch nonce and confirmed tx hash metadata to SDK results/errors."""
    try:
        if nonce is not None:
            obj._hl_nonce = int(nonce)
        if confirmed_tx_hash:
            obj._hl_confirmed_tx_hash = str(confirmed_tx_hash)
    except (AttributeError, TypeError) as exc:
        note_degraded(__name__, "attach_submit_meta", exc)


def _to_already_submitted_error(
    result: Exception,
    *,
    nonce: int | None = None,
    confirmed_tx_hash: str | None = None,
) -> Exception:
    """Convert duplicate/on-chain-confirmed errors into ``AlreadySubmittedError`` when available."""
    if type(result).__name__ == "AlreadySubmittedError":
        _attach_submit_meta(result, nonce=nonce, confirmed_tx_hash=confirmed_tx_hash)
        return result
    converted: Exception = result
    try:
        from allora_sdk.worker.types import AlreadySubmittedError  # type: ignore[import-not-found]

        raw_code = getattr(result, "code", None)
        code_int = int(raw_code) if raw_code is not None else 2
        codespace = str(getattr(result, "codespace", None) or "simulation")
        tx_hash = confirmed_tx_hash or getattr(result, "tx_hash", None)
        converted = AlreadySubmittedError(
            codespace=codespace,
            code=code_int,
            tx_hash=tx_hash,
            message=str(result),
        )
    except (ImportError, TypeError, ValueError) as exc:
        note_degraded(__name__, "convert_already_submitted_error", exc)
        converted = result
    _attach_submit_meta(converted, nonce=nonce, confirmed_tx_hash=confirmed_tx_hash)
    return converted


def _to_tx_expired_error(result: Exception, *, nonce: int | None = None) -> Exception:
    """Convert closed-window errors into ``TxExpiredError`` so SDK marks the nonce done."""
    if type(result).__name__ == "TxExpiredError":
        _attach_submit_meta(result, nonce=nonce)
        return result
    converted: Exception = result
    try:
        from allora_sdk.rpc_client.tx_manager import TxExpiredError  # type: ignore[import-not-found]

        converted = TxExpiredError(
            codespace="sdk",
            code=30,
            message=str(result),
            tx_hash=getattr(result, "tx_hash", None),
        )
    except (ImportError, TypeError, ValueError) as exc:
        note_degraded(__name__, "convert_tx_expired_error", exc)
        converted = result
    _attach_submit_meta(converted, nonce=nonce)
    return converted


def _classify_transient_submit_error(result: Any) -> str | None:
    """Return a transient retry reason for recoverable submit rejections, else ``None``."""
    if not isinstance(result, Exception):
        return None
    if _is_already_submitted_error(result) or _is_window_closed_error(result):
        return None
    code = getattr(result, "code", None)
    codespace = getattr(result, "codespace", None)
    msg = str(result).lower()
    if (code == 20 and codespace in ("sdk", "", None)) or "mempool is full" in msg:
        return "mempool_full"
    if "unfulfilled nonce not found" in msg:
        return "unfulfilled_nonce_lag"
    if type(result).__name__ == "AccountSequenceMismatchError" or "account sequence mismatch" in msg:
        return "account_sequence_mismatch"
    return None


async def _is_submission_window_closed(worker: Any, nonce: int) -> bool:
    """Return True when latest committed block height has reached/passed ``nonce + window``."""
    use_case = getattr(worker, "use_case", None)
    if use_case is None:
        return False
    try:
        topic = getattr(use_case, "_topic_cache", None)
        if topic is None:
            cached_topic_fn = getattr(use_case, "_cached_topic", None)
            if callable(cached_topic_fn):
                topic = await cast(Callable[[], Awaitable[Any]], cached_topic_fn)()
        window = int(getattr(topic, "worker_submission_window", 0) or 0) if topic is not None else 0
        if window <= 0:
            return False
        timeout_height = int(nonce) + window

        client = getattr(worker, "client", None)
        tm_query = getattr(getattr(client, "tendermint", None), "query", None) or getattr(
            getattr(client, "tx_manager", None), "tendermint_client", None
        )
        get_latest_block = getattr(tm_query, "get_latest_block", None)
        if not callable(get_latest_block):
            return False

        from allora_sdk.rpc_client.protos.cosmos.base.tendermint.v1beta1 import (  # type: ignore[import-not-found]
            GetLatestBlockRequest,
        )

        resp = await cast(Callable[[Any], Awaitable[Any]], get_latest_block)(GetLatestBlockRequest())
        block = getattr(resp, "sdk_block", None) or getattr(resp, "block", None)
        header = getattr(block, "header", None)
        height = int(getattr(header, "height", 0) or 0)
        return height > 0 and height >= timeout_height
    except Exception as exc:  # noqa: BLE001
        note_degraded(__name__, "check_window_closed", exc)
        return False


def _wrap_use_case_transient_retry(
    worker: Any,
    spec: AlloraTopicSpec,
    cfg: AlloraVolConfig,
    *,
    sleep_fn: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    window_closed_fn: Callable[[Any, int], Awaitable[bool]] | None = None,
    confirm_onchain_fn: Callable[[str, int], Awaitable[str | None]] | None = None,
) -> None:
    """Wrap ``worker.use_case.submit`` with bounded retry for transient node/mempool errors."""
    use_case = getattr(worker, "use_case", None)
    if use_case is None:
        return
    orig_submit_raw = getattr(use_case, "submit", None)
    if not callable(orig_submit_raw):
        return
    if getattr(orig_submit_raw, "_hl_transient_retry_wrapped", False):
        return
    orig_submit = cast(Callable[..., Awaitable[Any]], orig_submit_raw)

    topic_id = spec.topic_id_for(cfg.network)
    use_jitter = sleep_fn is asyncio.sleep
    check_closed = window_closed_fn or _is_submission_window_closed
    closed_nonces: set[int] = set()

    async def _default_confirm_onchain(addr: str, nonce_int: int) -> str | None:
        return await asyncio.to_thread(_lookup_confirmed_nonce_onchain, cfg, spec, addr, nonce_int)

    confirm_onchain = confirm_onchain_fn or _default_confirm_onchain

    def _mark_closed(nonce_int: int | None) -> None:
        if nonce_int is None:
            return
        closed_nonces.add(nonce_int)
        if len(closed_nonces) > 256:
            for old_nonce in sorted(closed_nonces)[: len(closed_nonces) - 256]:
                closed_nonces.discard(old_nonce)
        submitted_nonces = getattr(worker, "submitted_nonces", None)
        add_fn = getattr(submitted_nonces, "add", None)
        if callable(add_fn):
            add_fn(nonce_int)

    async def _retrying_submit(nonce: Any, account_seq: Any = None) -> Any:
        try:
            nonce_int: int | None = int(nonce)
        except (TypeError, ValueError):
            nonce_int = None

        if nonce_int is not None and nonce_int in closed_nonces:
            return _to_tx_expired_error(
                RuntimeError(f"submission window already closed for nonce {nonce_int}"),
                nonce=nonce_int,
            )

        attempts = 0
        last_reason: str | None = None
        while True:
            result = await orig_submit(nonce, account_seq)
            _attach_submit_meta(result, nonce=nonce_int)

            if _is_already_submitted_error(result):
                converted = _to_already_submitted_error(cast(Exception, result), nonce=nonce_int)
                if attempts > 0:
                    _record_submit_telemetry(
                        cfg,
                        spec,
                        event="transient_recovered",
                        nonce=nonce_int,
                        reason=last_reason,
                    )
                    logger.info(
                        "Recovered transient submit error %s topic_id=%d nonce=%s after %d retry(ies) (reason=%s)",
                        spec.name,
                        topic_id,
                        nonce,
                        attempts,
                        last_reason,
                    )
                return converted

            if _is_window_closed_error(result):
                _mark_closed(nonce_int)
                return result

            reason = _classify_transient_submit_error(result)
            if reason is None:
                if attempts > 0 and not isinstance(result, Exception):
                    _record_submit_telemetry(
                        cfg,
                        spec,
                        event="transient_recovered",
                        nonce=nonce_int,
                        reason=last_reason,
                    )
                    logger.info(
                        "Recovered transient submit error %s topic_id=%d nonce=%s after %d retry(ies) (reason=%s)",
                        spec.name,
                        topic_id,
                        nonce,
                        attempts,
                        last_reason,
                    )
                return result

            if reason == "account_sequence_mismatch" and nonce_int is not None:
                worker_addr = getattr(worker, "address", None)
                if isinstance(worker_addr, str) and worker_addr.strip():
                    confirmed_hash = await confirm_onchain(worker_addr, nonce_int)
                    if confirmed_hash:
                        if attempts > 0:
                            _record_submit_telemetry(
                                cfg,
                                spec,
                                event="transient_recovered",
                                nonce=nonce_int,
                                reason=last_reason,
                            )
                        logger.info(
                            "Confirmed on-chain after AccountSequenceMismatchError %s topic_id=%d nonce=%d tx_hash=%s",
                            spec.name,
                            topic_id,
                            nonce_int,
                            confirmed_hash,
                        )
                        return _to_already_submitted_error(
                            cast(Exception, result),
                            nonce=nonce_int,
                            confirmed_tx_hash=confirmed_hash,
                        )

            if nonce_int is not None and await check_closed(worker, nonce_int):
                _mark_closed(nonce_int)
                logger.info(
                    "Submission window already closed for %s topic_id=%d nonce=%d (skipping %s retry)",
                    spec.name,
                    topic_id,
                    nonce_int,
                    reason,
                )
                return _to_tx_expired_error(cast(Exception, result), nonce=nonce_int)

            ctx = getattr(worker, "_ctx", None)
            is_cancelled = getattr(ctx, "is_cancelled", None)
            if callable(is_cancelled) and is_cancelled():
                return result

            if attempts >= cfg.submit_transient_max_retries:
                _record_submit_telemetry(
                    cfg,
                    spec,
                    event="transient_exhausted",
                    nonce=nonce_int,
                    reason=reason,
                    error=str(result),
                )
                logger.warning(
                    "Transient submit retries exhausted %s topic_id=%d nonce=%s reason=%s attempts=%d err=%s",
                    spec.name,
                    topic_id,
                    nonce,
                    reason,
                    attempts,
                    result,
                )
                return result

            last_reason = reason
            delay = min(
                cfg.submit_transient_retry_max_secs,
                cfg.submit_transient_retry_base_secs * (1.5**attempts),
            )
            if use_jitter:
                delay += random.uniform(0.0, 0.75)
            attempts += 1
            _record_submit_telemetry(cfg, spec, event="transient_retry", nonce=nonce_int, reason=reason)
            logger.warning(
                "Transient submit error %s topic_id=%d nonce=%s reason=%s; retry %d/%d in %.2fs",
                spec.name,
                topic_id,
                nonce,
                reason,
                attempts,
                cfg.submit_transient_max_retries,
                delay,
            )
            await sleep_fn(delay)

    _retrying_submit._hl_transient_retry_wrapped = True  # type: ignore[attr-defined]
    use_case.submit = _retrying_submit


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

    spot_feats = build_spot_vol_features(spot_df)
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
    if stale_model:
        if not auto_train:
            raise FileNotFoundError(f"Model missing or stale for {spec.name}: {pkl_path}")
        meta = train_topic_model(spec, cfg, refresh_data=refresh_data, client=client)

    model = HybridVolModel.load(pkl_path)
    spot_df, perp_5m, oi_5m, taker_5m = _load_cached_data(
        spec,
        cfg,
        refresh_data=refresh_data,
        spot_days=cfg.inference_lookback_days,
        micro_days=cfg.inference_lookback_days,
        client=client,
    )
    if spot_df.empty:
        raise ValueError(f"No 1m spot bars available for inference on {spec.name}")

    spot_feats = build_spot_vol_features(spot_df)
    if spec.use_btc_spillover:
        btc_df = _load_btc_spot_1m(
            cfg,
            refresh_data=refresh_data,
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

    if start_delay_s > 0.0:
        await asyncio.sleep(start_delay_s)

    net_kwargs: dict[str, Any] = {"congestion_aware_fees": cfg.congestion_aware_fees}
    if cfg.grpc_url:
        net_kwargs["url"] = cfg.grpc_url
    if cfg.websocket_url:
        net_kwargs["websocket_url"] = cfg.websocket_url
    network_cfg = (
        AlloraNetworkConfig.testnet(**net_kwargs)
        if cfg.network == "testnet"
        else AlloraNetworkConfig.mainnet(**net_kwargs)
    )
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
        try:
            # Share one asyncio.Lock across topic workers using the same wallet to avoid sequence collisions.
            worker = AlloraWorker.inferer(
                topic_id=topic_id,
                network=network_cfg,
                wallet=wallet_cfg,
                api_key=api_key,
                fee_tier=FeeTier.PRIORITY,
                polling_interval=cfg.polling_interval_secs,
                account_sequence_retry_delay=cfg.account_sequence_retry_delay_secs,
                run=_run_model,
                lock=submission_lock,
                show_banner=(show_banner and attempts == 0),
            )
            _wrap_use_case_transient_retry(worker, spec, cfg)
            logger.info("Starting Allora worker %s (network=%s topic_id=%d)", spec.name, cfg.network, topic_id)
            async for result in worker.run():
                if isinstance(result, Exception):
                    if _is_already_submitted_error(result):
                        nonce = getattr(result, "nonce", None) or getattr(result, "_hl_nonce", None)
                        confirmed_tx_hash = getattr(result, "_hl_confirmed_tx_hash", None)
                        if confirmed_tx_hash:
                            _record_submission(cfg, spec, tx_hash=str(confirmed_tx_hash), nonce=nonce)
                            logger.info(
                                "Confirmed on-chain submission %s topic_id=%d nonce=%s tx_hash=%s",
                                spec.name,
                                topic_id,
                                nonce,
                                confirmed_tx_hash,
                            )
                        else:
                            _record_submit_telemetry(cfg, spec, event="already_submitted", nonce=nonce)
                            logger.info(
                                "Already submitted on-chain %s topic_id=%d nonce=%s",
                                spec.name,
                                topic_id,
                                nonce,
                            )
                    else:
                        note_degraded(__name__, f"sdk_worker_{spec.name}", result)
                        _record_submit_telemetry(cfg, spec, event="error", error=str(result))
                        logger.warning("Allora worker error %s topic_id=%d: %s", spec.name, topic_id, result)
                else:
                    tx_result = getattr(result, "tx_result", None)
                    tx_hash = getattr(result, "tx_hash", None) or getattr(tx_result, "txhash", None)
                    nonce = (
                        getattr(result, "nonce", None)
                        or getattr(result, "_hl_nonce", None)
                        or getattr(tx_result, "height", None)
                    )
                    _record_submission(cfg, spec, tx_hash=tx_hash, nonce=nonce)
                    logger.info("Submitted %s topic_id=%d nonce=%s tx_hash=%s", spec.name, topic_id, nonce, tx_hash)
            return
        except retryable as exc:
            attempts += 1
            note_degraded(__name__, f"sdk_worker_restart_{spec.name}", exc)
            logger.warning(
                "Allora worker %s topic_id=%d failed (attempt=%d): %s; retrying in %.1fs",
                spec.name,
                topic_id,
                attempts,
                exc,
                retry_delay_s,
            )
            if max_retries is not None and attempts >= max_retries:
                raise
            await asyncio.sleep(retry_delay_s)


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
