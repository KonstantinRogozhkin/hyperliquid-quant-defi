"""Independent V6 Basis ledger. Reject entries without two executable books at full size."""

from __future__ import annotations

from pathlib import Path
import re
import time
from typing import Any

import httpx

from hl_quant.apps.cex_dex_basis.config import CexDexBasisConfig
from hl_quant.apps.cex_dex_basis.engine import fetch_cex_quotes_map, fetch_hl_perp_quotes, run_cex_dex_basis_paper_tick
from hl_quant.cex_perp_public import fetch_cex_l2_book
from hl_quant.common.io import read_json_safe
from hl_quant.common.v6_books import PRIVATE
from hl_quant.cross_dex_scanner import compute_book_vwap, fetch_dex_l2_book
from hl_quant.hl_circuit_breaker import is_entries_halted

# Taker on both legs, both ways. Model a further 10 bp total execution drag.
CONFIG = CexDexBasisConfig(
    enabled_venues=("binance", "bybit", "bitget"),
    round_trip_fee_bps=24.0,
    slippage_bps=10.0,
    min_tick_interval_ms=1_800_000,
    tier0_idle_apr_pct=0.0,
)


def depth_ok(client: httpx.Client, cand: dict[str, Any]) -> bool:
    coin, venue = cand["coin"], cand["cex_venue"]
    if not re.fullmatch("[A-Z][A-Z0-9]{0,15}", coin) or venue not in CONFIG.enabled_venues:
        return False
    start = time.monotonic()
    hl = fetch_dex_l2_book(client, "hyperliquid", coin)
    cex = fetch_cex_l2_book(client, venue, coin + "USDT", hl_coin=coin)
    if time.monotonic() - start > 3 or any(not b or not a or b[0][0] >= a[0][0] for b, a in (hl, cex)):
        return False
    short_hl = cand["direction"] == "short_hl_long_cex"
    clip = CONFIG.slot_notional_usd
    h, hn = compute_book_vwap(hl[0 if short_hl else 1], clip)
    c, cn = compute_book_vwap(cex[1 if short_hl else 0], clip)
    if not h or not c or min(hn, cn) < clip - 1e-6:
        return False
    fx_bias = cand["raw_basis_bps"] - cand["basis_bps"]
    executable = (1 if short_hl else -1) * ((h / c - 1) * 1e4 - fx_bias)
    # The paper engine books marks. Reject entry when its slippage provision cannot cover the walk.
    return (
        CONFIG.round_trip_cost_bps(venue) + CONFIG.exit_basis_bps < executable <= CONFIG.max_entry_basis_bps
        and abs(cand["basis_bps"]) - executable <= CONFIG.slippage_bps / 2
    )


def advance_basis(root: Path, client: httpx.Client) -> None:
    directory = root / PRIVATE / "basis"
    state = read_json_safe(directory / "state.json") or {}
    hl = fetch_hl_perp_quotes(client)
    cex = fetch_cex_quotes_map(client, CONFIG.enabled_venues)
    if (
        not hl
        or len(cex) < 2
        or any(
            pos["coin"] not in hl or pos["coin"] not in cex.get(pos["cex_venue"], {})
            for pos in state.get("positions", [])
        )
    ):
        raise ValueError("Incomplete V6 basis marks")
    deadline = time.monotonic() + 12

    def accepts(cand: dict[str, Any]) -> bool:
        if time.monotonic() > deadline or is_entries_halted(root, now_ms=int(time.time() * 1000), fund=True)[0]:
            return False
        try:
            return depth_ok(client, cand)
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, RuntimeError):
            return False

    run_cex_dex_basis_paper_tick(
        None, state_dir=directory, cfg=CONFIG, hl_quotes=hl, cex_quotes=cex, entry_filter=accepts
    )
