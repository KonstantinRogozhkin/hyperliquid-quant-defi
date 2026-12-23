#!/usr/bin/env python3
"""Backtest the live cross-sectional books on Hyperliquid history, up to the day each one went live.

Writes ``frontend/src/data/strategyBacktests.json``, which the Live Desk draws before the paper track record.
Research only, no orders. Hyperliquid serves about 208 days of hourly candles, so history moves forward with
the day this runs: keep the committed file unless a book's config changes.

Example:
  build_strategy_backtests.py --cache-dir /tmp/hl-history --live-start 2026-12-05
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant.apps.xsec.history_replay import HOUR_MS, CoinHistory, coin_history, replay_book  # noqa: E402
from hl_quant.common.http import make_client  # noqa: E402
from hl_quant.hl_xs_meta_combiner import XS_SLEEVE_SPECS, _build_sleeve_configs  # noqa: E402

INFO_URL = "https://api.hyperliquid.xyz/info"
OUT = ROOT / "frontend" / "src" / "data" / "strategyBacktests.json"
MAX_CANDLES = 4_990

app = typer.Typer(add_completion=False, help=__doc__)


def _post(client: httpx.Client, body: dict[str, Any]) -> Any:
    for attempt in range(8):
        try:
            resp = client.post(INFO_URL, json=body)
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError:
            time.sleep(4 * (attempt + 1))
    raise SystemExit(f"Hyperliquid did not answer: {body.get('type')}")


def _fetch_coin(client: httpx.Client, coin: str, start: int, end: int) -> dict[str, Any]:
    req = {"coin": coin, "interval": "1h", "startTime": start, "endTime": end}
    bars = _post(client, {"type": "candleSnapshot", "req": req})
    funding: list[list[float]] = []
    cursor = start
    while cursor < end:
        page = _post(client, {"type": "fundingHistory", "coin": coin, "startTime": cursor, "endTime": end})
        funding += [[int(x["time"]), float(x["fundingRate"])] for x in page]
        time.sleep(1.1)  # public weight limit
        if len(page) < 500:
            break
        cursor = int(page[-1]["time"]) + 1
    return {"k": [[int(x["t"]), *(float(x[f]) for f in "hlcv")] for x in bars], "f": funding}


def load_history(cache: Path, *, max_coins: int, blacklist: set[str]) -> dict[str, CoinHistory]:
    cache.mkdir(parents=True, exist_ok=True)
    end = int(time.time() * 1000) // HOUR_MS * HOUR_MS
    with make_client(timeout=30.0) as client:
        # The books are sensitive to the coin list and its open interest: freeze both with the cache, so the
        # same cache always gives the same result.
        universe_path = cache / "_universe.json"
        if not universe_path.is_file():
            meta, ctxs = _post(client, {"type": "metaAndAssetCtxs"})
            oi = {
                u["name"]: round(float(c["openInterest"]) * float(c["markPx"]))
                for u, c in zip(meta["universe"], ctxs, strict=False)
                if not u.get("isDelisted") and c.get("markPx") and float(c["dayNtlVlm"]) >= 2.5e6
            }
            ranked = [c for c in sorted(oi, key=lambda c: -oi[c]) if c not in blacklist and oi[c] >= 6e6][:max_coins]
            universe_path.write_text(json.dumps({c: oi[c] for c in dict.fromkeys(["BTC", *ranked])}))
        oi = json.loads(universe_path.read_text())
        out: dict[str, CoinHistory] = {}
        for coin in oi:
            path = cache / f"{coin}.json"
            if not path.is_file():
                path.write_text(json.dumps(_fetch_coin(client, coin, end - MAX_CANDLES * HOUR_MS, end)))
                typer.echo(f"fetched {coin}")
            raw = json.loads(path.read_text())
            out[coin] = coin_history(raw["k"], raw["f"], oi[coin])
    return out


@app.command()
def main(
    cache_dir: Path = typer.Option(..., help="Where raw candles and funding are kept between runs."),
    live_start: str = typer.Option("2026-12-05", help="UTC day the paper books went live: the backtest ends there."),
    max_coins: int = typer.Option(30, help="Most liquid coins by open interest today."),
    workers: int = typer.Option(5),
    out: Path = typer.Option(OUT),
) -> None:
    cfgs = _build_sleeve_configs(None, specs=XS_SLEEVE_SPECS, realistic_alo_fill=True)
    blacklist = {c for cfg in cfgs.values() for c in cfg.blacklisted_coins}
    history = load_history(cache_dir, max_coins=max_coins, blacklist=blacklist)
    end_ms = int(datetime.fromisoformat(live_start).replace(tzinfo=timezone.utc).timestamp() * 1000)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {sid: pool.submit(replay_book, cfg, history, end_ms=end_ms) for sid, cfg in cfgs.items()}
        results = {sid: job.result() for sid, job in jobs.items()}
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "live_start": live_start,
        "coins": len(history),
        "open_interest_usd": {coin: h.oi_usd for coin, h in history.items()},
        "strategies": results,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    for sid, r in results.items():
        typer.echo(f"{sid}: {r['return_pct'][-1]}% over {len(r['dates']) - 1} d, Sharpe {r['sharpe']}, DD {r['max_drawdown_pct']}%")


if __name__ == "__main__":
    app()
