"""Submission guard, transient retry, and state telemetry helpers for Allora workers."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import logging
import random
import threading
from typing import Any, Awaitable, Callable, cast

from hl_quant.apps.allora.config import AlloraTopicSpec, AlloraVolConfig
from hl_quant.apps.allora.onchain import _lookup_confirmed_nonce_onchain, _lookup_tx_confirmed_by_hash
from hl_quant.common.degradation import note_degraded
from hl_quant.common.io import read_json_safe, write_json_atomic

logger = logging.getLogger("hl_quant.apps.allora.worker")
_STATE_LOCK = threading.Lock()
_TRANSIENT_GRPC_STATUS_NAMES: frozenset[str] = frozenset(
    {"CANCELLED", "DEADLINE_EXCEEDED", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "ABORTED"}
)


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
        elif event == "expired":
            if nonce is not None:
                entry["last_expired_nonce"] = int(nonce)
            entry["last_expired_at_utc"] = now_utc
            entry["expired_count"] = int(entry.get("expired_count") or 0) + 1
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


def _is_tx_timeout_error(result: Any) -> bool:
    """Return True when ``result`` is a ``TxTimeoutError`` instance."""
    return isinstance(result, Exception) and type(result).__name__ == "TxTimeoutError"


def _is_window_closed_error(result: Any) -> bool:
    """Return True when the submission window has already closed for this nonce."""
    if not isinstance(result, Exception):
        return False
    if type(result).__name__ == "TxExpiredError":
        return True
    msg = str(result).lower()
    return "timeout height" in msg and "closed" in msg


def _is_transport_failure(result: Any) -> bool:
    """Return True for gRPC/network/connection errors that warrant failover counting."""
    if not isinstance(result, Exception):
        return False
    if _is_tx_timeout_error(result) or isinstance(result, (TimeoutError, OSError)):
        return True
    return type(result).__name__ == "GRPCError"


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
    """Convert closed-window errors into ``TxExpiredError`` without nested ``TxError:`` noise."""
    if type(result).__name__ == "TxExpiredError":
        _attach_submit_meta(result, nonce=nonce)
        return result
    converted: Exception = result
    try:
        from allora_sdk.rpc_client.tx_manager import TxExpiredError  # type: ignore[import-not-found]

        raw_message = getattr(result, "message", None)
        clean_message = raw_message.strip() if isinstance(raw_message, str) and raw_message.strip() else str(result)
        converted = TxExpiredError(
            codespace="sdk",
            code=30,
            message=clean_message,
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
    if _is_tx_timeout_error(result):
        return None
    if type(result).__name__ == "GRPCError":
        status = getattr(result, "status", None)
        status_name = str(getattr(status, "name", status) or "").upper()
        if status_name in _TRANSIENT_GRPC_STATUS_NAMES:
            return "grpc_transient"
    if isinstance(result, TimeoutError):
        return "timeout_deadline_exceeded"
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


async def _confirm_submission_onchain(
    worker: Any,
    result: Exception,
    nonce_int: int | None,
    *,
    confirm_onchain_fn: Callable[[str, int], Awaitable[str | None]],
    confirm_tx_hash_fn: Callable[[str], Awaitable[bool]],
    check_tx_hash: bool = False,
) -> str | None:
    """Return confirmed txhash via sender/nonce lookup or direct txhash query, else ``None``."""
    worker_addr = getattr(worker, "address", None)
    if nonce_int is not None and isinstance(worker_addr, str) and worker_addr.strip():
        confirmed_hash = await confirm_onchain_fn(worker_addr, nonce_int)
        if confirmed_hash:
            return confirmed_hash
    if check_tx_hash:
        raw_hash = getattr(result, "tx_hash", None)
        if isinstance(raw_hash, str) and raw_hash.strip():
            tx_hash = raw_hash.strip()
            if await confirm_tx_hash_fn(tx_hash):
                return tx_hash
    return None


def _wrap_tx_manager_wait_timeout(worker: Any, cfg: AlloraVolConfig) -> None:
    """Ensure ``tx_manager.wait_for_tx`` waits at least ``cfg.tx_wait_min_timeout_secs``."""
    tx_manager = getattr(getattr(worker, "client", None), "tx_manager", None)
    if tx_manager is None:
        return
    orig_wait_raw = getattr(tx_manager, "wait_for_tx", None)
    if not callable(orig_wait_raw) or getattr(orig_wait_raw, "_hl_wait_timeout_wrapped", False):
        return
    orig_wait = cast(Callable[..., Awaitable[Any]], orig_wait_raw)
    min_secs = float(cfg.tx_wait_min_timeout_secs)

    async def _wait_for_tx_clamped(
        tx_hash: str,
        timeout: int | float | timedelta | None = None,
        poll_period: int | float | timedelta | None = None,
    ) -> Any:
        eff_timeout: int | float | timedelta
        if timeout is None:
            eff_timeout = timedelta(seconds=min_secs)
        elif isinstance(timeout, timedelta):
            eff_timeout = timeout if timeout.total_seconds() >= min_secs else timedelta(seconds=min_secs)
        else:
            eff_timeout = timeout if float(timeout) >= min_secs else timedelta(seconds=min_secs)
        return await orig_wait(tx_hash, timeout=eff_timeout, poll_period=poll_period)

    _wait_for_tx_clamped._hl_wait_timeout_wrapped = True  # type: ignore[attr-defined]
    tx_manager.wait_for_tx = _wait_for_tx_clamped


def _wrap_use_case_transient_retry(
    worker: Any,
    spec: AlloraTopicSpec,
    cfg: AlloraVolConfig,
    *,
    sleep_fn: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    window_closed_fn: Callable[[Any, int], Awaitable[bool]] | None = None,
    confirm_onchain_fn: Callable[[str, int], Awaitable[str | None]] | None = None,
    confirm_tx_hash_fn: Callable[[str], Awaitable[bool]] | None = None,
) -> None:
    """Wrap ``worker.use_case.submit`` with bounded retry for transient node/mempool errors."""
    use_case = getattr(worker, "use_case", None)
    if use_case is None:
        return
    orig_submit_raw = getattr(use_case, "submit", None)
    if not callable(orig_submit_raw) or getattr(orig_submit_raw, "_hl_transient_retry_wrapped", False):
        return
    orig_submit = cast(Callable[..., Awaitable[Any]], orig_submit_raw)

    topic_id = spec.topic_id_for(cfg.network)
    use_jitter = sleep_fn is asyncio.sleep
    check_closed = window_closed_fn or _is_submission_window_closed
    closed_nonces: set[int] = set()

    async def _default_confirm_onchain(addr: str, nonce_int: int) -> str | None:
        return await asyncio.to_thread(_lookup_confirmed_nonce_onchain, cfg, spec, addr, nonce_int)

    async def _default_confirm_tx_hash(tx_hash: str) -> bool:
        return await asyncio.to_thread(_lookup_tx_confirmed_by_hash, cfg, tx_hash)

    confirm_onchain = confirm_onchain_fn or _default_confirm_onchain
    confirm_tx_hash = confirm_tx_hash_fn or _default_confirm_tx_hash

    def _mark_submitted(nonce_int: int | None) -> None:
        if nonce_int is None:
            return
        submitted_nonces = getattr(worker, "submitted_nonces", None)
        add_fn = getattr(submitted_nonces, "add", None)
        if callable(add_fn):
            add_fn(nonce_int)

    def _mark_closed(nonce_int: int | None) -> None:
        if nonce_int is None:
            return
        closed_nonces.add(nonce_int)
        if len(closed_nonces) > 256:
            for old_nonce in sorted(closed_nonces)[: len(closed_nonces) - 256]:
                closed_nonces.discard(old_nonce)
        _mark_submitted(nonce_int)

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
                _mark_submitted(nonce_int)
                if attempts > 0:
                    _record_submit_telemetry(cfg, spec, event="transient_recovered", nonce=nonce_int, reason=last_reason)
                    logger.info(
                        "Recovered transient submit error %s topic_id=%d nonce=%s after %d retry(ies) (reason=%s)",
                        spec.name, topic_id, nonce, attempts, last_reason,
                    )
                confirmed_hash = await _confirm_submission_onchain(
                    worker,
                    cast(Exception, result),
                    nonce_int,
                    confirm_onchain_fn=confirm_onchain,
                    confirm_tx_hash_fn=confirm_tx_hash,
                    check_tx_hash=False,
                )
                return _to_already_submitted_error(
                    cast(Exception, result), nonce=nonce_int, confirmed_tx_hash=confirmed_hash
                )

            if _is_tx_timeout_error(result):
                confirmed_hash = await _confirm_submission_onchain(
                    worker,
                    cast(Exception, result),
                    nonce_int,
                    confirm_onchain_fn=confirm_onchain,
                    confirm_tx_hash_fn=confirm_tx_hash,
                    check_tx_hash=True,
                )
                if confirmed_hash:
                    if attempts > 0:
                        _record_submit_telemetry(
                            cfg, spec, event="transient_recovered", nonce=nonce_int, reason=last_reason
                        )
                    logger.info(
                        "Confirmed on-chain after TxTimeoutError %s topic_id=%d nonce=%s tx_hash=%s",
                        spec.name, topic_id, nonce, confirmed_hash,
                    )
                    return _to_already_submitted_error(
                        cast(Exception, result), nonce=nonce_int, confirmed_tx_hash=confirmed_hash
                    )
                if _is_window_closed_error(result) or (
                    nonce_int is not None and await check_closed(worker, nonce_int)
                ):
                    _mark_closed(nonce_int)
                    return _to_tx_expired_error(cast(Exception, result), nonce=nonce_int)
                return result

            if _is_window_closed_error(result):
                _mark_closed(nonce_int)
                return _to_tx_expired_error(cast(Exception, result), nonce=nonce_int)

            reason = _classify_transient_submit_error(result)
            if reason is None:
                if not isinstance(result, Exception):
                    _mark_submitted(nonce_int)
                if attempts > 0 and not isinstance(result, Exception):
                    _record_submit_telemetry(cfg, spec, event="transient_recovered", nonce=nonce_int, reason=last_reason)
                    logger.info(
                        "Recovered transient submit error %s topic_id=%d nonce=%s after %d retry(ies) (reason=%s)",
                        spec.name, topic_id, nonce, attempts, last_reason,
                    )
                return result

            if reason in ("account_sequence_mismatch", "unfulfilled_nonce_lag"):
                confirmed_hash = await _confirm_submission_onchain(
                    worker,
                    cast(Exception, result),
                    nonce_int,
                    confirm_onchain_fn=confirm_onchain,
                    confirm_tx_hash_fn=confirm_tx_hash,
                )
                if confirmed_hash:
                    if attempts > 0:
                        _record_submit_telemetry(
                            cfg, spec, event="transient_recovered", nonce=nonce_int, reason=last_reason
                        )
                    logger.info(
                        "Confirmed on-chain after %s %s topic_id=%d nonce=%s tx_hash=%s",
                        reason, spec.name, topic_id, nonce, confirmed_hash,
                    )
                    return _to_already_submitted_error(
                        cast(Exception, result), nonce=nonce_int, confirmed_tx_hash=confirmed_hash
                    )

            if nonce_int is not None and await check_closed(worker, nonce_int):
                _mark_closed(nonce_int)
                logger.info(
                    "Submission window already closed for %s topic_id=%d nonce=%d (skipping %s retry)",
                    spec.name, topic_id, nonce_int, reason,
                )
                return _to_tx_expired_error(cast(Exception, result), nonce=nonce_int)

            ctx = getattr(worker, "_ctx", None)
            is_cancelled = getattr(ctx, "is_cancelled", None)
            if callable(is_cancelled) and is_cancelled():
                return result

            if attempts >= cfg.submit_transient_max_retries:
                _record_submit_telemetry(
                    cfg, spec, event="transient_exhausted", nonce=nonce_int, reason=reason, error=str(result)
                )
                logger.warning(
                    "Transient submit retries exhausted %s topic_id=%d nonce=%s reason=%s attempts=%d err=%s",
                    spec.name, topic_id, nonce, reason, attempts, result,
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
                spec.name, topic_id, nonce, reason, attempts, cfg.submit_transient_max_retries, delay,
            )
            await sleep_fn(delay)

    _retrying_submit._hl_transient_retry_wrapped = True  # type: ignore[attr-defined]
    use_case.submit = _retrying_submit
