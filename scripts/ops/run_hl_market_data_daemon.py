#!/usr/bin/env python3
"""Run the read-only Hyperliquid public WebSocket MarketDataDaemon (ADR-002).

Strictly read-only public market data (``wss://api.hyperliquid.xyz/ws``) — zero signing keys,
zero order execution. Persists atomic cross-process snapshots to
``<data-root>/hl_market_data_bus/snapshot.json``.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import signal
import sys

import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant.market_data_bus import (  # noqa: E402
    HL_PUBLIC_WS_URL,
    MarketDataBus,
    MarketDataDaemon,
    SharedMarketSnapshotStore,
)

DEFAULT_DAEMON_COINS = "BTC,ETH,SOL,HYPE,xyz:NVDA,xyz:TSLA,xyz:SILVER,PENDLE,ENA,WIF"

app = typer.Typer(add_completion=False, help=__doc__)


def _parse_coins(raw: str) -> list[str]:
    return [c.strip() for c in raw.split(",") if c.strip()]


async def _run_daemon_async(
    *,
    data_root: Path,
    coins: list[str],
    duration_sec: float | None,
    flush_interval_sec: float,
    max_stale_ms: int,
) -> dict[str, object]:
    store = SharedMarketSnapshotStore(data_root)
    bus = MarketDataBus(snapshot_store=store, max_stale_ms=max_stale_ms)
    daemon = MarketDataDaemon(
        bus,
        coins,
        ws_url=HL_PUBLIC_WS_URL,
        flush_interval_sec=flush_interval_sec,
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
                f"[market-data] starting public WS daemon (coins={len(coins)}, flush={flush_interval_sec}s, max_stale_ms={max_stale_ms}, snapshot={store.path})",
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
        Path(os.environ.get("HL_DATA_DIR", str(ROOT / "data"))) / "paper",
        "--data-root",
        help="Data root directory (writes hl_market_data_bus/snapshot.json underneath)",
    ),
    coins: str = typer.Option(
        os.environ.get("HL_MARKET_DATA_COINS", DEFAULT_DAEMON_COINS),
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
        help="Periodic atomic snapshot flush interval in seconds",
    ),
    max_stale_ms: int = typer.Option(
        10_000,
        "--max-stale-ms",
        min=100,
        help="Per-coin feed staleness threshold in milliseconds",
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
            max_stale_ms=max_stale_ms,
        )
    )
    typer.echo(json.dumps(summary, default=str))


if __name__ == "__main__":
    app()
