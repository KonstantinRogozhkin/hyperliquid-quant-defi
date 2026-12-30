"""Build and config fingerprints stamped on states, trades and rebalances.

Both helpers are read by the paper books, the market maker and diagnostics alike, so they live below all of
them. ``hl_quant.diagnostics.standards`` (and its facades) re-export them for older imports.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import json
from typing import Any

from hl_quant.common.env import build_sha as env_build_sha


def current_build_sha(default: str = "dev") -> str:
    """Return current build SHA from ``HL_BUILD_SHA`` env var."""
    return env_build_sha(default)


_DYNAMIC_RATE_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "idle_cash_lending_apr_pct",
        "reserve_benchmark_apr_pct",
        "reserve_tier0_apr_pct",
        "live_tier0_apr_pct",
        "default_tier0_lending_apr_pct",
        "default_hlp_apr_pct",
        "usdt_usdc_fx_rate",
        "live_borrow_apr_pct",
    }
)


def _stable_text(value: Any) -> str:
    """``str(value)``, but a set prints sorted: its own order changes with ``PYTHONHASHSEED``, so with every process."""
    if not isinstance(value, (set, frozenset)) or not value:
        return str(value)
    body = ", ".join(sorted(_stable_text(v) if isinstance(v, frozenset) else repr(v) for v in value))
    return f"{{{body}}}" if isinstance(value, set) else f"frozenset({{{body}}})"


def compute_config_hash(cfg: Any) -> str:
    """Compute a deterministic 12-char SHA-256 hash of a strategy/allocator config.

    Excludes ephemeral live market-rate fields (e.g. ``idle_cash_lending_apr_pct``,
    ``reserve_benchmark_apr_pct``) so hourly rate drift does not churn ``config_hash``
    every tick and fragment epoch tracking.
    """
    if cfg is None:
        return "default"
    if is_dataclass(cfg) and not isinstance(cfg, type):
        payload: Any = asdict(cfg)
    elif isinstance(cfg, dict):
        payload = dict(cfg)
    elif hasattr(cfg, "__dict__"):
        payload = {k: v for k, v in vars(cfg).items() if not k.startswith("_")}
    else:
        payload = str(cfg)
    if isinstance(payload, dict):
        payload = {k: v for k, v in payload.items() if k not in _DYNAMIC_RATE_CONFIG_KEYS}
    raw = json.dumps(payload, sort_keys=True, default=_stable_text, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
