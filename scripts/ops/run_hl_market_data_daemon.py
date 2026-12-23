#!/usr/bin/env python3
"""Run the read-only Hyperliquid public WebSocket MarketDataDaemon (ADR-002).

Strictly read-only public market data (``wss://api.hyperliquid.xyz/ws``) — zero signing keys,
zero order execution. Persists atomic cross-process snapshots to
``<data-root>/hl_market_data_bus/snapshot.json`` (or ``<snapshot-dir>/snapshot.json``).

Besides the base coins and the MM universe it subscribes to every perp coin held in the paper
books' open positions (refreshed every minute), so live prices exist for all of them.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
import json
import os
from pathlib import Path
import signal
import sys
from typing import TypedDict

import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant.common.config_loader import (  # noqa: E402
    build_eligibility_policy_from_config,
    load_strategy_config,
)
from hl_quant.data.ws_universe import ListedCoins  # noqa: E402
from hl_quant.instrument_registry import canonicalize_coin  # noqa: E402
from hl_quant.market_data_bus import (  # noqa: E402
    HL_PUBLIC_WS_URL,
    MarketDataBus,
    MarketDataDaemon,
    SharedMarketSnapshotStore,
)

DEFAULT_DAEMON_COINS = "BTC,ETH,SOL,HYPE,xyz:NVDA,xyz:TSLA,xyz:SILVER,PENDLE,ENA,WIF"


class MarketDataDefaults(TypedDict):
    default_coins: str
    max_stale_ms: int
    blacklist: frozenset[str]


def load_market_data_daemon_defaults(config_root: Path | None = None) -> MarketDataDefaults:
    """Load declarative defaults for the public WS MarketDataDaemon from ``config/``."""
    mm_cfg = load_strategy_config("mm_hip3", config_root=config_root)
    elig = build_eligibility_policy_from_config(config_root=config_root)
    max_stale_ms = max(100, int(float(mm_cfg.get("max_feed_stale_ms", 10_000.0))))
    default_coins = [
        c
        for c in (x.strip() for x in DEFAULT_DAEMON_COINS.split(","))
        if c and canonicalize_coin(c) not in elig.blacklist
    ]
    return {
        "max_stale_ms": max_stale_ms,
        "default_coins": ",".join(default_coins),
        "blacklist": elig.blacklist,
    }


_DAEMON_DEFAULTS = load_market_data_daemon_defaults()

app = typer.Typer(add_completion=False, help=__doc__)


def _parse_coins(raw: str) -> list[str]:
    return [c.strip() for c in raw.split(",") if c.strip()]


def _position_coins_enabled() -> bool:
    return os.environ.get("HL_MARKET_DATA_POSITION_COINS", "1").strip().lower() not in {"0", "false", "no", "off"}


def resolve_daemon_coins(
    data_root: Path,
    base_coins: Sequence[str],
    *,
    include_positions: bool | None = None,
) -> list[str]:
    """Combine base/CLI coins with active non-toxic unified MM universe coins and open-position coins."""
    merged = list(dict.fromkeys(str(c).strip() for c in base_coins if str(c).strip()))
    try:
        from hl_quant.domain.mm_universe import resolve_unified_mm_universe

        uni = resolve_unified_mm_universe(Path(data_root))
        if uni.selected_coins:
            merged = list(dict.fromkeys([*merged, *uni.selected_coins]))
    except Exception:
        pass
    if include_positions if include_positions is not None else _position_coins_enabled():
        try:
            from hl_quant.hl_live_marks import open_position_coins

            blacklist = _DAEMON_DEFAULTS["blacklist"]
            held = [c for c in open_position_coins(Path(data_root)) if canonicalize_coin(c) not in blacklist]
            merged = list(dict.fromkeys([*merged, *held]))
        except Exception:
            pass
    return merged


async def _run_daemon_async(
    *,
    data_root: Path,
    coins: list[str],
    duration_sec: float | None,
    flush_interval_sec: float,
    full_snapshot_interval_sec: float = 2.5,
    max_stale_ms: int,
    coin_refresh_interval_sec: float = 60.0,
    snapshot_dir: Path | None = None,
) -> dict[str, object]:
    # Also subscribe to unified non-toxic MM coins so low-latency-runner never starves for L2 books.
    base_coins = list(coins)
    coins = resolve_daemon_coins(data_root, base_coins)

    store = (
        SharedMarketSnapshotStore(path=Path(snapshot_dir) / "snapshot.json")
        if snapshot_dir is not None
        else SharedMarketSnapshotStore(data_root)
    )
    bus = MarketDataBus(
        snapshot_store=store,
        max_stale_ms=max_stale_ms,
        ignore_spot_index_mids=True,
    )
    daemon = MarketDataDaemon(
        bus,
        coins,
        ws_url=HL_PUBLIC_WS_URL,
        flush_interval_sec=flush_interval_sec,
        full_snapshot_interval_sec=full_snapshot_interval_sec,
        coin_refresh_fn=ListedCoins(lambda: resolve_daemon_coins(data_root, base_coins)),
        coin_refresh_interval_sec=coin_refresh_interval_sec,
    )
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _trigger_stop() -> None:
        stop_event.set()

    installed_signals: list[int] = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _trigger_stop)
            installed_signals.append(sig)
        except (NotImplementedError, RuntimeError):
            signal.signal(sig, lambda _s, _f: loop.call_soon_threadsafe(stop_event.set))

    try:
        daemon_logging = duration_sec is None
        if daemon_logging:
            print(
                f"[market-data] starting public WS daemon (coins={len(coins)}, flush={flush_interval_sec}s, "
                f"full_flush={full_snapshot_interval_sec}s, max_stale_ms={max_stale_ms}, snapshot={store.path})",
                file=sys.stderr,
                flush=True,
            )

        async def _heartbeat_logger() -> None:
            while not stop_event.is_set():
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=60.0)
                    break
                except asyncio.TimeoutError:
                    snap = bus.snapshot()
                    print(
                        f"[market-data] heartbeat seq={snap.seq} ws_connected={snap.ws_connected} "
                        f"coins={len(snap.books_by_coin)} stale={len(snap.stale_coins)} "
                        f"reconnects={snap.reconnect_count} dropped={snap.dropped_messages}",
                        file=sys.stderr,
                        flush=True,
                    )

        hb_task = asyncio.create_task(_heartbeat_logger()) if daemon_logging else None
        try:
            summary = await daemon.run(stop_event=stop_event, duration_sec=duration_sec)
        finally:
            if hb_task is not None:
                hb_task.cancel()
                try:
                    await hb_task
                except asyncio.CancelledError:
                    pass
        summary["snapshot_path"] = str(store.path)
        summary["hot_snapshot_path"] = str(store.hot_path)
        return summary
    finally:
        for sig in installed_signals:
            try:
                loop.remove_signal_handler(sig)
            except (NotImplementedError, RuntimeError):
                pass


@app.command()
def main(
    data_root: Path = typer.Option(
        Path(os.environ.get("HL_DATA_DIR", str(ROOT / "data"))) / "paper",  # noqa: B008 - env read once at CLI start
        "--data-root",
        help="Data root directory (writes hl_market_data_bus/snapshot.json underneath)",
    ),
    coins: str = typer.Option(
        os.environ.get("HL_MARKET_DATA_COINS", str(_DAEMON_DEFAULTS["default_coins"])),
        "--coins",
        help="Comma-separated list of Hyperliquid coins to subscribe to",
    ),
    duration_sec: float | None = typer.Option(
        None,
        "--duration-sec",
        help="Optional finite run duration in seconds (default: run until SIGTERM/SIGINT)",
    ),
    flush_interval_sec: float = typer.Option(
        0.5,
        "--flush-interval-sec",
        min=0.05,
        help="Periodic atomic hot_snapshot.json flush interval in seconds",
    ),
    full_snapshot_interval_sec: float = typer.Option(
        2.5,
        "--full-snapshot-interval-sec",
        min=0.1,
        help="Periodic atomic full snapshot.json flush interval in seconds",
    ),
    max_stale_ms: int = typer.Option(
        _DAEMON_DEFAULTS["max_stale_ms"],
        "--max-stale-ms",
        min=100,
        help="Per-coin feed staleness threshold in milliseconds",
    ),
    snapshot_dir: Path | None = typer.Option(  # noqa: B008 - typer option object
        None,
        "--snapshot-dir",
        help=(
            "Write snapshot.json/hot_snapshot.json here instead of <data-root>/hl_market_data_bus "
            "(an isolated store that no trading job reads, e.g. <data-root>/hl_live_marks)"
        ),
    ),
) -> None:
    coin_list = _parse_coins(coins)
    if not coin_list:
        typer.echo("At least one coin must be provided via --coins", err=True)
        raise typer.Exit(2)

    summary = asyncio.run(
        _run_daemon_async(
            data_root=data_root,
            coins=coin_list,
            duration_sec=duration_sec,
            flush_interval_sec=flush_interval_sec,
            full_snapshot_interval_sec=full_snapshot_interval_sec,
            max_stale_ms=max_stale_ms,
            snapshot_dir=snapshot_dir,
        )
    )
    typer.echo(json.dumps(summary, default=str))


if __name__ == "__main__":
    app()
