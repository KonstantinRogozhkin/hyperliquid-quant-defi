"""Testnet executor configuration helpers: env flags, default paths, target loading, error redaction.

Moved verbatim from ``scripts/analytics/run_hl_testnet_executor.py``, which stays the CLI entrypoint.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import time

import typer

from hl_quant.common.env import data_dir as env_data_dir, data_root as env_data_root, env_bool_strict, env_str
from hl_quant import hl_testnet_executor as ex
from hl_quant.execution.breaker_freshness import h6_feed_gap
from hl_quant.risk.testnet_limits import TESTNET_LIMIT_BOUNDS, UnreadableLimitError, bounded_limit, number_or_nan

# Repository root (four levels above this file), the same directory the CLI script resolves as ``ROOT``.
ROOT = Path(__file__).resolve().parents[4]

_REDACT_BOT_TOKEN_RE = re.compile(r"bot\d+:[A-Za-z0-9_-]{20,}")
_REDACT_HEX64_RE = re.compile(r"(?<![0-9a-fA-F])(?:0x)?[0-9a-fA-F]{64}(?![0-9a-fA-F])")
_REDACT_EVM40_RE = re.compile(r"\b0x[0-9a-fA-F]{40}\b")


def _redact_transfer_error(raw: str) -> str:
    s = _REDACT_BOT_TOKEN_RE.sub("bot[REDACTED]", str(raw))
    s = _REDACT_HEX64_RE.sub("0x[REDACTED_KEY]", s)
    s = _REDACT_EVM40_RE.sub(lambda m: f"{m.group(0)[:6]}...{m.group(0)[-4:]}", s)
    return s[:400]


def _env_float(name: str, fallback: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return fallback
    try:
        val = float(raw)
        return val if math.isfinite(val) else fallback
    except ValueError:
        return fallback


def env_testnet_limit(name: str, given: float | None, unset: float, *, opens_positions: bool) -> float:
    """The limit or entry filter ``name``: the CLI value ``given``, else the env var, else ``unset``.

    A limit stays within its ceiling in code (``risk.testnet_limits``). An unreadable value refuses the run (exit
    code 2, so the job is reported as failed) when it ``opens_positions``. A run that only reduces or reports goes on
    with the fallback in code: it must not stop because of a typo. The setting is named in the log only: the text of
    the refusal becomes the job's public ``last_error``.
    """
    raw: float | str = given if given is not None else env_str(name)
    if raw == "":
        return unset
    try:
        limit = bounded_limit(name, raw)
    except UnreadableLimitError as exc:
        if opens_positions:
            typer.echo(f"testnet_limit: {exc}", err=True)
            raise typer.BadParameter("a Testnet limit or entry filter cannot be read, no new orders") from exc
        limit = TESTNET_LIMIT_BOUNDS[name].fallback if name in TESTNET_LIMIT_BOUNDS else unset
        typer.echo(f"testnet_limit: {exc}; {limit:g} applies", err=True)
        return limit
    if limit != number_or_nan(raw):
        typer.echo(f"testnet_limit: {name} is outside its range in code; {limit:g} applies", err=True)
    return limit


# Becomes the public ``last_error`` of the market maker's job, so it names no setting.
MM_REFUSAL = "a market maker setting cannot be read, no quotes"


def unreadable_numbers(**settings: float) -> list[str]:
    """Names of the ``settings`` that are not finite numbers, also written to the log."""
    names = [name for name, value in settings.items() if not math.isfinite(value)]
    if names:
        typer.echo(f"not a number: {', '.join(names)}", err=True)
    return names


def _liquidity_ctx_source() -> str:
    """Where the 24h volume / OI entry floors read from: ``mainnet`` (default) or ``testnet``."""
    raw = os.getenv("HL_TESTNET_LIQUIDITY_CTX_SOURCE", "").strip().lower()
    return "testnet" if raw == "testnet" else "mainnet"


def _env_flag(name: str, default: bool = False) -> bool:
    """Execution-plane flag: fail-closed ``env_bool_strict`` (a garbage value is always ``False``)."""
    return env_bool_strict(name, default)


def _default_paper_root(repo_root: Path = ROOT) -> Path:
    data_root = env_data_root()
    if data_root:
        return Path(data_root)
    data_dir = env_data_dir()
    if data_dir:
        return Path(data_dir) / "paper"
    return repo_root / "data/paper"


_load_stat_arb_targets = ex.stat_arb_state_to_target_weights


def _load_h6_stressed_coins(onchain_events_json: Path | None) -> set[str]:
    """Return coins flagged with H6 mark/oracle or crowded-funding stress (block new entries).

    A stale snapshot flags no coin: the circuit breaker already stops every entry for it.
    """
    if onchain_events_json is None or not onchain_events_json.is_file():
        return set()
    try:
        doc = json.loads(onchain_events_json.read_text(encoding="utf-8"))
    except Exception:
        return set()
    if not isinstance(doc, dict) or h6_feed_gap(doc, int(time.time() * 1000)):
        return set()
    out: set[str] = set()
    for ev in doc.get("h6_events") or []:
        if not isinstance(ev, dict):
            continue
        coin = str(ev.get("coin") or "").strip()
        if not coin:
            continue
        stress_type = str(ev.get("stress_type") or "").strip().upper()
        if bool(ev.get("alert")) or stress_type in ("CROWDED_FUNDING_BASIS", "ORACLE_DECOUPLING"):
            out.add(coin)
    return out


def _apply_target_caps_and_gross(
    weights: dict[str, float],
    limits: ex.RiskLimits,
    *,
    max_gross: float,
) -> dict[str, float]:
    """Enforce per-coin caps and gross leverage limit without zero-centering hedge signs."""
    capped: dict[str, float] = {}
    for c, w in weights.items():
        if not math.isfinite(w) or abs(w) < 1e-4:
            continue
        cap = limits.coin_weight_cap(c)
        capped[c] = math.copysign(min(abs(w), cap), w) if cap > 0.0 else float(w)
    gross = sum(abs(w) for w in capped.values())
    if max_gross >= 0.0 and gross > max_gross + 1e-9 and gross > 1e-9:
        scale = max_gross / gross
        capped = {c: w * scale for c, w in capped.items()}
    return {c: round(w, 6) for c, w in capped.items() if abs(w) >= 1e-4}


def _load_targets(
    state_json: Path | None,
    targets_str: str | None,
    *,
    signal_source: str | None = None,
    stat_arb_state_json: Path | None = None,
    spot_perp_state_json: Path | None = None,
    xs_funding_shock_state_json: Path | None = None,
    xs_funding_vr_state_json: Path | None = None,
    micro_alpha_state_json: Path | None = None,
    xs_meta_combiner_state_json: Path | None = None,
    component_trace: dict[str, dict[str, float]] | None = None,
    allowed_coins: tuple[str, ...] | None = ("*",),
) -> dict[str, float]:
    try:
        return ex.resolve_executor_target_weights(
            state_json,
            targets_str,
            signal_source=signal_source,
            stat_arb_state_json=stat_arb_state_json,
            spot_perp_state_json=spot_perp_state_json,
            xs_funding_shock_state_json=xs_funding_shock_state_json,
            xs_funding_vr_state_json=xs_funding_vr_state_json,
            micro_alpha_state_json=micro_alpha_state_json,
            xs_meta_combiner_state_json=xs_meta_combiner_state_json,
            allowed_coins=allowed_coins,
            component_trace=component_trace,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
