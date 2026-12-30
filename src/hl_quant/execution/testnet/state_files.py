"""Locked, atomic state files of the executor and the per-coin stop-loss cooldowns kept in one of them."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

from hl_quant.risk.precision import safe_int
from hl_quant.risk.violations import AccountSnapshot, RiskLimits, evaluate_coin_stop_losses


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """PID- and thread-safe atomic JSON write with guaranteed cleanup on error."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


@contextmanager
def hwm_file_lock(path: Path) -> Iterator[None]:
    """Exclusive cross-process flock serializing executor and risk-probe updates to ``hl_testnet_hwm.json``."""
    lock_path = path.with_name(f".{path.name}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _load_coin_sl_cooldowns(path: Path | None, now_ms: int) -> dict[str, int]:
    if path is None or not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, int] = {}
    for k, v in raw.items():
        coin = str(k or "").strip()
        until_ms = safe_int(v)
        if until_ms is None:
            continue
        if coin and until_ms > now_ms:
            out[coin] = until_ms
    return out


def _save_coin_sl_cooldowns(path: Path, cooldowns: dict[str, int]) -> None:
    _atomic_write_json(path, {str(k): int(v) for k, v in sorted(cooldowns.items())})


def detect_coin_stop_loss_and_cooldowns(
    account: AccountSnapshot,
    limits: RiskLimits,
    reference_px: dict[str, float] | None = None,
    bbo: dict[str, tuple[float, float, int]] | None = None,
    now_ms: int | None = None,
    stop_loss_cooldowns_path: Path | None = None,
    *,
    foreign_coins: set[str] | None = None,
) -> tuple[list[str], dict[str, int], set[str]]:
    """Read-only evaluation of per-coin unrealized-loss stop-losses and active cooldowns.

    Returns ``(coin_stop_loss_triggered, active_sl_cooldowns, sl_active_coins)`` without
    mutating ``stop_loss_cooldowns_path`` (persisting new triggers remains strictly inside
    ``execute_rebalance_cycle``).
    """
    ts_now = int(now_ms if now_ms is not None else time.time() * 1000)
    active_sl_cooldowns: dict[str, int] = {}
    if (
        stop_loss_cooldowns_path is not None
        and limits.coin_stop_loss_cooldown_hours > 0.0
        and stop_loss_cooldowns_path.is_file()
    ):
        with hwm_file_lock(stop_loss_cooldowns_path):
            active_sl_cooldowns = _load_coin_sl_cooldowns(stop_loss_cooldowns_path, ts_now)

    coin_stop_loss_triggered, sl_active_coins = evaluate_coin_stop_losses(
        account,
        limits,
        reference_px=reference_px,
        bbo=bbo,
        active_cooldowns=active_sl_cooldowns,
        foreign_coins=foreign_coins,
    )
    return coin_stop_loss_triggered, active_sl_cooldowns, sl_active_coins
