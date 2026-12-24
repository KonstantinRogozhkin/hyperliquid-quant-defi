"""Hourly archive of fund state that the paper ledgers overwrite (read-only, no execution).

Allocation experiments need to know what the fund held and decided at each hour, including
sleeves and models that were later dropped. ``ticks.parquet`` / ``rebalances.parquet`` already keep
autopilot history; this archive adds the rest, which is otherwise replaced on every tick:

* one JSON line per run in ``snapshots/<UTC day>.jsonl``: autopilot weights and risk telemetry,
  the forward-trial summary, every telemetry sleeve's equity and compact positions, the risk stress
  report, the promoted pool summary and the public Hyperliquid perp context (marks, funding, OI,
  leverage limits, margin table hash);
* margin tables under ``margin_tables/<sha256>.json`` whenever their content changes;
* once per UTC day, 1m candles and hourly funding for the coins the cross-sectional sleeves held
  that day, under ``market/<UTC day>/``.

Only the public Hyperliquid ``/info`` endpoint is called. Files use backed-up suffixes
(``.jsonl``, ``.json``, ``.parquet``).
"""

from __future__ import annotations

from collections.abc import Callable, Container, Iterable, Mapping
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.jsonl_log import has_torn_tail
from hl_quant.common.state_io import exclusive_directory
from hl_quant.diagnostics.telemetry.risk_stress import build_risk_stress_payload
from hl_quant.domain.strategy_registry import STRATEGY_REGISTRY, telemetry_sleeve_folders, xsec_engine_ids
from hl_quant.hyperliquid import HyperliquidInfoClient, collect_candles, collect_funding
from hl_quant.publication import STATUS_COMPLETE
from hl_quant.common.portfolio_store import cohort_summary_path, portfolio_store

ARCHIVE_DIR = "hl_allocation_archive"
SCHEMA = "hl_allocation_archive_v1"
DAY_MS = 86_400_000
HOUR_MS = 3_600_000

AUTOPILOT_FIELDS = (
    "observed_at_utc",
    "last_tick_ms",
    "net_equity_usd",
    "gross_equity_usd",
    "target_weights",
    "actual_weights",
    "sleeve_allocations_usd",
    "last_sleeve_equities",
    "yield_stack_apr_pct",
    "yield_stack_weight",
    "risk_telemetry",
)
# Candles of 1m interval stay available for about 3.5 days; retry unfinished days within that window.
MARKET_BACKLOG_DAYS = 3
ASSET_CTX_FIELDS = ("markPx", "midPx", "oraclePx", "funding", "openInterest", "premium", "dayNtlVlm")

InfoFn = Callable[[dict[str, Any]], Any]


def _utc_day(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


def _scalar_fields(row: Mapping[str, Any], *, depth: int = 2) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in row.items():
        if value is None or isinstance(value, (str, int, float, bool)):
            out[str(key)] = value
        elif depth > 0 and isinstance(value, Mapping):
            out[str(key)] = _scalar_fields(value, depth=depth - 1)
    return out


def _compact_positions(positions: Any) -> Any:
    """Keep every scalar field of each position (legs, sides, sizes, prices); drop lists such as timelines.

    Sleeves store different position schemas (single coin, cross-venue pairs, HIP-3 long/short legs),
    so no shared whitelist can keep the exposure of all of them.
    """

    def pick(row: Any) -> Any:
        return _scalar_fields(row) if isinstance(row, Mapping) else None

    if isinstance(positions, Mapping):
        return {str(coin): pick(row) for coin, row in positions.items()}
    if isinstance(positions, list):
        return [pick(row) for row in positions]
    return None


def _sleeves(data_root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sleeve_id, folder in telemetry_sleeve_folders().items():
        state = read_json_safe(data_root / folder / "state.json")
        if not isinstance(state, dict):
            continue
        out[sleeve_id] = {
            "equity_usd": state.get("equity_usd"),
            "starting_capital_usd": state.get("starting_capital_usd"),
            "positions": _compact_positions(state.get("positions")),
        }
    return out


def _promoted_pool(data_root: Path) -> Any:
    spec = STRATEGY_REGISTRY.get("promoted_alpha_pool_paper")
    if spec is None or not spec.artifact_dir:
        return None
    return read_json_safe(data_root / spec.artifact_dir / "pool_summary.json")


def _market(info: InfoFn, archive: Path) -> dict[str, Any]:
    body = info({"type": "metaAndAssetCtxs"})
    if not (isinstance(body, list) and len(body) >= 2 and isinstance(body[0], dict) and isinstance(body[1], list)):
        raise ValueError("unexpected metaAndAssetCtxs shape")
    universe = body[0].get("universe") or []
    if len(universe) != len(body[1]):
        raise ValueError("metaAndAssetCtxs universe/context length mismatch")
    tables = body[0].get("marginTables") or []
    raw = json.dumps(tables, sort_keys=True, separators=(",", ":")).encode()
    tables_sha = hashlib.sha256(raw).hexdigest()
    tables_path = archive / "margin_tables" / f"{tables_sha}.json"
    if not tables_path.exists():
        write_json_atomic(tables_path, {"margin_tables": tables})
    assets: dict[str, Any] = {}
    delisted: list[str] = []
    for meta, ctx in zip(universe, body[1], strict=True):
        if not isinstance(meta, dict) or not isinstance(ctx, dict):
            continue
        name = str(meta.get("name") or "")
        if not name:
            continue
        if meta.get("isDelisted"):
            delisted.append(name)
            continue
        row = {k: ctx.get(k) for k in ASSET_CTX_FIELDS}
        row.update(maxLeverage=meta.get("maxLeverage"), marginTableId=meta.get("marginTableId"))
        assets[name] = row
    return {"margin_tables_sha256": tables_sha, "assets": assets, "delisted": delisted}


def build_snapshot(data_root: Path, *, now_ms: int, info: InfoFn | None) -> dict[str, Any]:
    """One archive line. Each section fails on its own and is reported under ``errors``."""
    archive = data_root / ARCHIVE_DIR
    snap: dict[str, Any] = {
        "schema": SCHEMA,
        "observed_ms": now_ms,
        "hour_ms": now_ms // HOUR_MS * HOUR_MS,
        "errors": {},
    }

    def section(name: str, fn: Callable[[], Any]) -> None:
        try:
            snap[name] = fn()
        except Exception as exc:  # noqa: BLE001 - one broken source must not drop the others
            snap[name] = None
            snap["errors"][name] = f"{type(exc).__name__}: {str(exc)[:200]}"

    def autopilot() -> dict[str, Any]:
        state = read_json_safe(portfolio_store(data_root).state)
        if not isinstance(state, dict):
            raise FileNotFoundError("hl_autopilot/state.json")
        return {k: state[k] for k in AUTOPILOT_FIELDS if k in state}

    section("autopilot", autopilot)
    section("forward_trial", lambda: read_json_safe(cohort_summary_path(data_root)))
    section("sleeves", lambda: _sleeves(data_root))
    section("risk_stress", lambda: build_risk_stress_payload(data_root))
    section("promoted_pool", lambda: _promoted_pool(data_root))
    if info is not None:
        section("market", lambda: _market(info, archive))
    return snap


def _read_day(archive: Path, day: str) -> list[dict[str, Any]]:
    path = archive / "snapshots" / f"{day}.jsonl"
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def append_snapshot(data_root: Path, snap: dict[str, Any]) -> bool:
    """Append ``snap`` unless this hour already has a clean line (a scheduler retry)."""
    archive = data_root / ARCHIVE_DIR
    day = _utc_day(int(snap["observed_ms"]))
    (archive / "snapshots").mkdir(parents=True, exist_ok=True)
    with exclusive_directory(archive / "snapshots"):
        if any(r.get("hour_ms") == snap["hour_ms"] and not r.get("errors") for r in _read_day(archive, day)):
            return False
        line = json.dumps(snap, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)
        path = archive / "snapshots" / f"{day}.jsonl"
        prefix = "\n" if has_torn_tail(path) else ""
        with path.open("a", encoding="utf-8") as fh:
            fh.write(prefix + line + "\n")
    return True


def held_xs_coins(snapshots: Iterable[Mapping[str, Any]]) -> list[str]:
    """Coins any cross-sectional sleeve held in the given snapshots."""
    xs_ids = set(xsec_engine_ids())
    coins: set[str] = set()
    for snap in snapshots:
        for sleeve_id, sleeve in (snap.get("sleeves") or {}).items():
            positions = (sleeve or {}).get("positions") if sleeve_id in xs_ids else None
            if isinstance(positions, Mapping):
                coins.update(str(c) for c in positions if str(c).isalnum())
    return sorted(coins)


def archive_market_day(
    data_root: Path,
    *,
    day: str,
    coins: list[str],
    client: HyperliquidInfoClient,
    now_ms: int,
    delisted: Container[str] = (),
) -> dict[str, Any]:
    """Store one closed UTC day of 1m candles and funding; publish only when every listed coin succeeded.

    A held coin that was ``delisted`` while in a book can never complete: it goes to the manifest's ``missing``
    instead of blocking the other coins until their 1m candles expire.
    """
    out = data_root / ARCHIVE_DIR / "market" / day
    manifest_path = out / "manifest.json"
    done = read_json_safe(manifest_path)
    if isinstance(done, dict):
        return {"day": day, "status": "exists", "coins": done.get("coins", [])}
    start = int(datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)
    end = start + DAY_MS - 1
    if end >= now_ms:
        return {"day": day, "status": "not_closed"}
    candles, funding, failures = [], [], []
    missing: list[str] = []
    for coin in coins:
        problems = missing if coin in delisted else failures
        try:
            got = {
                "candles": collect_candles(client, coin, "1m", start, end, now_ms=now_ms),
                "funding": collect_funding(client, coin, start, end, now_ms=now_ms),
            }
        except Exception as exc:  # noqa: BLE001 - report every missing coin, retry next hour
            problems.append(f"{coin}:{type(exc).__name__}")
            continue
        # Empty or truncated history must stay retryable, not be published as a finished day.
        incomplete = [f"{coin}:{name}_{c.status}" for name, c in got.items() if c.status != STATUS_COMPLETE]
        if incomplete:
            problems.extend(incomplete)
            continue
        candles.append(got["candles"].rows)
        funding.append(got["funding"].rows)
    if failures:
        return {"day": day, "status": "failed", "failures": failures}
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, frames in (("candles_1m", candles), ("funding", funding)):
        frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        tmp = out / f".tmp-{name}.parquet"
        frame.to_parquet(tmp, index=False)
        tmp.replace(out / f"{name}.parquet")
        counts[name] = len(frame)
    write_json_atomic(
        manifest_path,
        {"schema": SCHEMA, "day": day, "coins": coins, "missing": missing, "rows": counts, "observed_ms": now_ms},
    )
    return {"day": day, "status": "archived", "coins": coins, "missing": missing, "rows": counts}


def run_archive(
    data_root: Path,
    *,
    now_ms: int,
    client: HyperliquidInfoClient | None,
) -> dict[str, Any]:
    """Hourly entry point: append a snapshot, then archive yesterday's market data if missing."""
    archive = data_root / ARCHIVE_DIR
    snap = build_snapshot(data_root, now_ms=now_ms, info=client.info if client is not None else None)
    written = append_snapshot(data_root, snap)
    summary: dict[str, Any] = {
        "schema": SCHEMA,
        "observed_ms": now_ms,
        "snapshot_written": written,
        "snapshot_errors": snap["errors"],
    }
    if client is not None:
        days = []
        delisted = (snap.get("market") or {}).get("delisted") or []
        for back in range(MARKET_BACKLOG_DAYS, 0, -1):
            day = _utc_day(now_ms - back * DAY_MS)
            if (archive / "market" / day / "manifest.json").is_file():
                continue
            held = _read_day(archive, day)
            if not held and back > 1:
                continue  # nothing was archived that day, so no held coins to fetch
            coins = held_xs_coins(held or [snap])
            days.append(
                archive_market_day(data_root, day=day, coins=coins, client=client, now_ms=now_ms, delisted=delisted)
            )
        summary["market_days"] = days
    write_json_atomic(archive / "latest.json", summary)
    return summary


def default_now_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)


__all__ = [
    "ARCHIVE_DIR",
    "append_snapshot",
    "archive_market_day",
    "build_snapshot",
    "default_now_ms",
    "held_xs_coins",
    "run_archive",
]
