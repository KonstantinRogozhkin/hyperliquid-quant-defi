"""Read-only Allora REST API helpers for on-chain submission verification."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlencode

import httpx

from hl_quant.apps.allora.config import AlloraTopicSpec, AlloraVolConfig
from hl_quant.common.degradation import note_degraded
from hl_quant.common.http import make_client
from hl_quant.common.io import read_json_safe


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _extract_matching_nonces(tx_obj: Any, *, topic_id: int, spec_name: str) -> list[int]:
    """Return ``InsertWorkerPayloadRequest`` epoch nonces matching ``topic_id``."""
    tx_body = tx_obj.get("body") if isinstance(tx_obj, dict) else None
    messages = tx_body.get("messages") if isinstance(tx_body, dict) else None
    if not isinstance(messages, list):
        return []
    matched: list[int] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        if "InsertWorkerPayloadRequest" not in str(msg.get("@type") or ""):
            continue
        raw_bundle = msg.get("worker_data_bundle")
        bundle: dict[str, Any] = raw_bundle if isinstance(raw_bundle, dict) else msg
        try:
            msg_topic = int(bundle.get("topic_id"))  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            note_degraded(__name__, f"onchain_topic_parse_{spec_name}", exc)
            continue
        if msg_topic != topic_id:
            continue
        nonce_obj = bundle.get("nonce")
        if not isinstance(nonce_obj, dict):
            continue
        try:
            matched.append(int(nonce_obj.get("block_height")))  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            note_degraded(__name__, f"onchain_nonce_parse_{spec_name}", exc)
    return matched


def _lookup_confirmed_nonce_onchain(
    cfg: AlloraVolConfig,
    spec: AlloraTopicSpec,
    worker_address: str,
    nonce: int,
    *,
    client: httpx.Client | None = None,
) -> str | None:
    """Return confirmed txhash for ``(topic_id, nonce)`` from Allora REST API, or ``None``."""
    addr = worker_address.strip()
    if not addr:
        return None
    topic_id = spec.topic_id_for(cfg.network)
    target_nonce = int(nonce)
    params: dict[str, str] = {
        "query": f"message.sender='{addr}'",
        "limit": "10",
        "order_by": "ORDER_BY_DESC",
    }
    url = f"{cfg.effective_rest_url}/cosmos/tx/v1beta1/txs?{urlencode(params)}"
    owns_client = client is None
    http = client or make_client(timeout=10.0, retries=1)
    try:
        resp = http.get(url)
        resp.raise_for_status()
        payload = resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        note_degraded(__name__, f"onchain_confirm_{spec.name}", exc)
        return None
    finally:
        if owns_client:
            http.close()

    tx_responses = payload.get("tx_responses") if isinstance(payload, dict) else None
    txs = payload.get("txs") if isinstance(payload, dict) else None
    if not isinstance(tx_responses, list):
        return None

    for idx, tx_resp in enumerate(tx_responses):
        if not isinstance(tx_resp, dict):
            continue
        try:
            code = int(tx_resp.get("code") or 0)
        except (TypeError, ValueError):
            code = -1
        if code != 0:
            continue
        tx_obj = txs[idx] if isinstance(txs, list) and idx < len(txs) else None
        matched_nonces = _extract_matching_nonces(tx_obj, topic_id=topic_id, spec_name=spec.name)
        if target_nonce in matched_nonces:
            tx_hash = str(tx_resp.get("txhash") or "").strip()
            if tx_hash:
                return tx_hash
    return None


def _lookup_tx_confirmed_by_hash(
    cfg: AlloraVolConfig,
    tx_hash: str,
    *,
    client: httpx.Client | None = None,
) -> bool:
    """Return True when ``tx_hash`` is confirmed on-chain with ``code == 0``."""
    cleaned = tx_hash.strip()
    if not cleaned:
        return False
    url = f"{cfg.effective_rest_url}/cosmos/tx/v1beta1/txs/{cleaned}"
    owns_client = client is None
    http = client or make_client(timeout=8.0, retries=1)
    try:
        resp = http.get(url)
        resp.raise_for_status()
        payload = resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        note_degraded(__name__, "onchain_confirm_tx_hash", exc)
        return False
    finally:
        if owns_client:
            http.close()

    tx_resp = payload.get("tx_response") if isinstance(payload, dict) else None
    if not isinstance(tx_resp, dict):
        return False
    raw_code = tx_resp.get("code")
    if raw_code is None:
        return False
    try:
        return int(raw_code) == 0
    except (TypeError, ValueError) as exc:
        note_degraded(__name__, "onchain_confirm_tx_hash_code", exc)
        return False


def query_onchain_submissions(
    cfg: AlloraVolConfig,
    specs: tuple[AlloraTopicSpec, ...],
    *,
    hours: float = 12.0,
    worker_addresses: Mapping[str, str] | None = None,
    default_address: str | None = None,
    max_pages: int = 5,
    timeout_s: float = 15.0,
    retries: int = 2,
    client: httpx.Client | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Query Allora REST API for confirmed and failed on-chain worker submissions (read-only)."""
    if hours <= 0.0:
        raise ValueError(f"hours must be > 0, got {hours}")
    if max_pages < 1:
        raise ValueError(f"max_pages must be >= 1, got {max_pages}")

    now = now_utc or datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=hours)
    state = read_json_safe(cfg.cache_dir / "state.json")
    state_map = state if isinstance(state, dict) else {}
    raw_addrs = state_map.get("worker_addresses")
    addr_map: dict[str, Any] = dict(raw_addrs) if isinstance(raw_addrs, dict) else {}
    if worker_addresses:
        addr_map.update(worker_addresses)
    primary_addr = (
        default_address.strip()
        if isinstance(default_address, str) and default_address.strip()
        else (state_map.get("worker_address") if isinstance(state_map.get("worker_address"), str) else None)
    )
    rest_url = cfg.effective_rest_url

    owns_client = client is None
    http = client or make_client(timeout=timeout_s, retries=retries)
    topics_out: list[dict[str, Any]] = []
    try:
        for spec in specs:
            topic_id = spec.topic_id_for(cfg.network)
            addr = addr_map.get(spec.name)
            if not isinstance(addr, str) or not addr.strip():
                addr = primary_addr
            if not addr:
                topics_out.append(
                    {
                        "name": spec.name,
                        "asset": spec.asset,
                        "topic_id": topic_id,
                        "worker_address": None,
                        "confirmed_txs": 0,
                        "failed_txs": 0,
                        "confirmed_unique_nonces": 0,
                        "latest_confirmed_nonce": None,
                        "latest_confirmed_tx_hash": None,
                        "latest_confirmed_at_utc": None,
                        "confirmed_per_hour": 0.0,
                    }
                )
                continue

            confirmed_txs = 0
            failed_txs = 0
            unique_nonces: set[int] = set()
            latest_nonce: int | None = None
            latest_hash: str | None = None
            latest_ts: datetime | None = None
            query_error: str | None = None
            truncated = False
            page_limit = 100

            for page in range(1, max_pages + 1):
                params: dict[str, str] = {
                    "query": f"message.sender='{addr}'",
                    "limit": str(page_limit),
                    "page": str(page),
                    "order_by": "ORDER_BY_DESC",
                }
                url = f"{rest_url}/cosmos/tx/v1beta1/txs?{urlencode(params)}"
                try:
                    resp = http.get(url)
                    resp.raise_for_status()
                    payload = resp.json()
                except (httpx.HTTPError, ValueError) as exc:
                    note_degraded(__name__, f"onchain_query_{spec.name}", exc)
                    query_error = str(exc)
                    break

                tx_responses = payload.get("tx_responses") if isinstance(payload, dict) else None
                txs = payload.get("txs") if isinstance(payload, dict) else None
                if not isinstance(tx_responses, list) or not tx_responses:
                    break

                try:
                    total = int(payload.get("total") or 0) if isinstance(payload, dict) else 0
                except (TypeError, ValueError):
                    total = 0

                hit_cutoff = False
                for idx, tx_resp in enumerate(tx_responses):
                    if not isinstance(tx_resp, dict):
                        continue
                    ts = _parse_iso_utc(tx_resp.get("timestamp"))
                    if ts is not None and ts < cutoff:
                        hit_cutoff = True
                        break
                    tx_obj = txs[idx] if isinstance(txs, list) and idx < len(txs) else None
                    matched_nonces = _extract_matching_nonces(tx_obj, topic_id=topic_id, spec_name=spec.name)
                    if not matched_nonces:
                        continue

                    try:
                        code = int(tx_resp.get("code") or 0)
                    except (TypeError, ValueError):
                        code = -1
                    if code == 0:
                        confirmed_txs += 1
                        unique_nonces.update(matched_nonces)
                        if latest_ts is None or (ts is not None and ts > latest_ts):
                            latest_ts = ts
                            latest_hash = str(tx_resp.get("txhash") or "") or None
                            latest_nonce = max(matched_nonces)
                    else:
                        failed_txs += 1

                if hit_cutoff:
                    break
                if total > 0 and page * page_limit >= total:
                    break
                if total == 0 and len(tx_responses) < page_limit:
                    break
                if page == max_pages:
                    truncated = (total > max_pages * page_limit) or (len(tx_responses) == page_limit)

            row: dict[str, Any] = {
                "name": spec.name,
                "asset": spec.asset,
                "topic_id": topic_id,
                "worker_address": addr,
                "confirmed_txs": confirmed_txs,
                "failed_txs": failed_txs,
                "confirmed_unique_nonces": len(unique_nonces),
                "latest_confirmed_nonce": latest_nonce,
                "latest_confirmed_tx_hash": latest_hash,
                "latest_confirmed_at_utc": latest_ts.strftime("%Y-%m-%dT%H:%M:%SZ") if latest_ts else None,
                "confirmed_per_hour": round(len(unique_nonces) / hours, 2),
                "truncated": truncated,
            }
            if query_error is not None:
                row["query_error"] = query_error
            topics_out.append(row)
    finally:
        if owns_client:
            http.close()

    return {
        "network": cfg.network,
        "rest_url": rest_url,
        "window_hours": hours,
        "queried_at_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "topics": topics_out,
    }
