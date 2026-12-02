#!/usr/bin/env python3
"""Run one read-only passive Avellaneda-Stoikov MM paper queue tick."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import httpx
import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant import hl_mm_avellaneda_stoikov as mm  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)

BINANCE_BOOK_TICKER_URL = "https://fapi.binance.com/fapi/v1/ticker/bookTicker"
OKX_SWAP_TICKERS_URL = "https://www.okx.com/api/v5/market/tickers?instType=SWAP"


def fetch_cex_bbo_mids(client: httpx.Client, coins: tuple[str, ...] = mm.DEFAULT_MM_RETARGET_COINS) -> dict[str, float]:
    """Fetch live Binance Futures (or OKX Swap fallback) BBO mids in a single fast REST call."""
    sym_to_coin = {sym: c for c in coins if (sym := mm.binance_futures_symbol(c)) is not None}
    if sym_to_coin:
        try:
            resp = client.get(BINANCE_BOOK_TICKER_URL, timeout=4.0)
            if resp.status_code == 200 and isinstance(resp.json(), list):
                out: dict[str, float] = {}
                for row in resp.json():
                    if not isinstance(row, dict):
                        continue
                    coin = sym_to_coin.get(str(row.get("symbol") or ""))
                    if not coin:
                        continue
                    bid = float(row.get("bidPrice") or 0.0)
                    ask = float(row.get("askPrice") or 0.0)
                    if bid > 0.0 and ask > 0.0 and math.isfinite(bid) and math.isfinite(ask):
                        out[coin] = 0.5 * (bid + ask)
                if out:
                    return out
        except Exception:
            pass

    okx_to_coin = {f"{c.upper()}-USDT-SWAP": c for c in coins if ":" not in c}
    if not okx_to_coin:
        return {}
    try:
        resp = client.get(OKX_SWAP_TICKERS_URL, timeout=4.0)
        if resp.status_code == 200 and isinstance(resp.json(), dict):
            rows = resp.json().get("data") or []
            out = {}
            for row in rows:
                if not isinstance(row, dict):
                    continue
                coin = okx_to_coin.get(str(row.get("instId") or ""))
                if not coin:
                    continue
                bid = float(row.get("bidPx") or 0.0)
                ask = float(row.get("askPx") or 0.0)
                if bid > 0.0 and ask > 0.0 and math.isfinite(bid) and math.isfinite(ask):
                    out[coin] = 0.5 * (bid + ask)
            return out
    except Exception:
        pass
    return {}


def load_liq_cascade_biases(data_root: Path) -> dict[str, float]:
    """Read H2 liquidation cluster walls from ``hl_liq_funding/latest.json`` (or ``hl_liq_funding_alpha/snapshot.json``)."""
    candidates = [
        data_root / "hl_liq_funding" / "latest.json",
        data_root / "hl_liq_funding_alpha" / "snapshot.json",
    ]
    doc: dict | None = None
    for path in candidates:
        if path.is_file():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    doc = loaded
                    break
            except Exception:
                continue
    if not doc:
        return {}
    clusters = doc.get("clusters") or []
    out: dict[str, float] = {}
    for c in clusters:
        if not isinstance(c, dict):
            continue
        coin = str(c.get("coin") or "").strip()
        if not coin:
            continue
        if c.get("liq_cascade_bias") is not None:
            try:
                val = float(c["liq_cascade_bias"])
                if math.isfinite(val):
                    out[coin] = max(-1.0, min(1.0, val))
                    continue
            except (TypeError, ValueError):
                pass
        bias_str = str(c.get("cascade_bias") or "balanced")
        long_0_2 = float(c.get("long_liq_0_2_usd") or 0.0)
        short_0_2 = float(c.get("short_liq_0_2_usd") or 0.0)
        tot_0_2 = long_0_2 + short_0_2
        if bias_str == "downside_cascade":
            strength = (long_0_2 / tot_0_2) if tot_0_2 > 0.0 else 1.0
            out[coin] = -max(0.25, min(1.0, strength))
        elif bias_str == "upside_squeeze":
            strength = (short_0_2 / tot_0_2) if tot_0_2 > 0.0 else 1.0
            out[coin] = max(0.25, min(1.0, strength))
    return out


@app.command()
def main(
    data_root: Path = typer.Option(ROOT / "data/paper", help="Paper artifacts root directory"),
    out_subdir: str = typer.Option("hl_mm_paper_queue", help="Output subdirectory under data_root"),
    coins: str = typer.Option(
        "AUTO",
        "--coins",
        envvar="HL_MM_COINS",
        help="Comma-separated Hyperliquid coins (or 'AUTO' for HIP-3 Growth Mode + mid-liq alt discovery)",
    ),
    hip3_growth_mode: bool = typer.Option(
        True,
        "--hip3-growth-mode/--no-hip3-growth-mode",
        envvar="HL_MM_HIP3_GROWTH_MODE",
        help="Enable HIP-3 Growth Mode 0.30 bps maker fee tier for HIP-3 markets (native HyperCore perps use Tier-0 1.5 bps)",
    ),
    min_book_spread_bps: float = typer.Option(
        5.0,
        "--min-book-spread-bps",
        envvar="HL_MM_MIN_BOOK_SPREAD_BPS",
        help="Minimum L2 book spread in bps to quote (0 disables)",
    ),
    exclude_compressed_majors: bool | None = typer.Option(
        None,
        "--exclude-compressed-majors/--allow-compressed-majors",
        envvar="HL_MM_EXCLUDE_COMPRESSED_MAJORS",
        help="Exclude compressed-spread majors (BTC/ETH/SOL/HYPE); defaults to True when --coins=AUTO, False when explicit --coins passed",
    ),
    max_calibration_age_hours: float = typer.Option(
        3.0,
        "--max-calibration-age-hours",
        envvar="HL_MM_MAX_CALIBRATION_AGE_HOURS",
        help="Maximum calibration.json age in hours before marking calibration_stale",
    ),
) -> None:
    raw_coins = coins.strip()
    if not raw_coins:
        raise typer.BadParameter("coins must be non-empty")
    is_auto = raw_coins.upper() == "AUTO"
    eff_min_spread = max(0.0, float(min_book_spread_bps))
    eff_exclude_majors = is_auto if exclude_compressed_majors is None else bool(exclude_compressed_majors)
    params = mm.ASParams(
        hip3_growth_mode=hip3_growth_mode,
        min_book_spread_bps=eff_min_spread,
        exclude_compressed_majors=eff_exclude_majors,
        max_quoting_half_spread_bps=8.0,
        paper_adverse_pause_bps=-5.0,
        lead_pull_bps=1.0,
    )
    liq_biases = load_liq_cascade_biases(data_root)
    with httpx.Client(timeout=15.0) as client:
        if is_auto:
            coin_tuple = mm.discover_mm_target_coins(client, min_book_spread_bps=eff_min_spread)
        else:
            coin_tuple = tuple(c.strip() for c in raw_coins.split(",") if c.strip())
        if not coin_tuple:
            raise typer.BadParameter("coins must be non-empty")
        cex_mids = fetch_cex_bbo_mids(client, coins=coin_tuple)
        res = mm.run_mm_paper_queue_tick(
            data_root,
            client=client,
            coins=coin_tuple,
            out_subdir=out_subdir,
            params=params,
            cex_mids=cex_mids or None,
            liq_cascade_biases=liq_biases or None,
            max_calibration_age_hours=max_calibration_age_hours,
        )
    typer.echo(json.dumps({"equity_usd": res.get("equity_usd"), "coins": len(res.get("summaries") or {})}))


if __name__ == "__main__":
    app()
