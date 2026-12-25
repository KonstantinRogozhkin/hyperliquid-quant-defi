"""H6 of the on-chain scan: how far the book, the mark and the oracle of a coin are apart.

This is the market input of the global circuit breaker (``hl_quant.execution.market_stress`` reads it).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from hl_quant.common.io import write_json_atomic
from hl_quant.common.num import as_float

if TYPE_CHECKING:
    from hl_quant.hl_onchain_event_alpha import OnChainEventConfig

# A gap in any of these coins stops the fund on its own.
SYSTEMIC_COINS: tuple[str, ...] = ("BTC", "ETH", "SOL", "HYPE")


def extract_h6_book_mark_oracle_dislocations(
    perps_raw: dict[str, dict[str, Any]],
    *,
    ts_ms: int,
    cfg: OnChainEventConfig,
) -> list[dict[str, Any]]:
    """Extract H6 ``BookMid vs Mark vs Oracle`` stress dislocations across liquid HyperCore perps.

    Separates three distinct microstructure regimes:
    - ``CRASH_BOOK_STRESS``: ``|mid_vs_mark_bps| >= 50`` (acute liquidation book vacuum, highest alert priority).
    - ``ORACLE_DECOUPLING``: ``|mark_vs_oracle_bps| >= 50`` under normal funding (``|funding APR| < 150%``).
    - ``CROWDED_FUNDING_BASIS``: ``|mark_vs_oracle_bps| >= 50`` paired with extreme funding
      (e.g., ``INIT`` at ``-494% APR``) — structural crowded-short discount logged for study without
      spamming crash alerts unless it exceeds ``h6_crowded_basis_alert_bps`` (200 bps). Never used for the
      breaker's systemic coins: there a lasting gap causes the extreme funding, not the other way round.
    """
    rows: list[dict[str, Any]] = []
    for coin, info in perps_raw.items():
        day_vol = as_float(info.get("day_vol_usd"))
        mark_px = as_float(info.get("mark_px"))
        mid_px = as_float(info.get("mid_px")) if as_float(info.get("mid_px")) > 0 else mark_px
        oracle_px = as_float(info.get("oracle_px")) if as_float(info.get("oracle_px")) > 0 else mark_px
        fund_h = as_float(info.get("funding_hourly"))
        fund_apr = fund_h * 24.0 * 365.0 * 100.0
        if day_vol < cfg.h6_min_vol_usd or mark_px <= 0 or oracle_px <= 0 or mid_px <= 0:
            continue
        mid_vs_mark_bps = (mid_px - mark_px) / mark_px * 1e4
        mark_vs_oracle_bps = (mark_px - oracle_px) / oracle_px * 1e4
        max_disloc = max(abs(mid_vs_mark_bps), abs(mark_vs_oracle_bps))
        if max_disloc < cfg.h6_min_log_bps:
            continue

        is_book_crash = abs(mid_vs_mark_bps) >= cfg.h6_alert_mid_mark_bps
        is_crowded_funding = coin.upper() not in SYSTEMIC_COINS and abs(fund_apr) >= cfg.h6_crowded_funding_apr_pct
        if is_book_crash:
            stress_type = "CRASH_BOOK_STRESS"
            is_alert = True
        elif abs(mid_vs_mark_bps) >= abs(mark_vs_oracle_bps):
            stress_type = "BOOK_STRESS"
            is_alert = False
        elif is_crowded_funding:
            stress_type = "CROWDED_FUNDING_BASIS"
            is_alert = abs(mark_vs_oracle_bps) >= cfg.h6_crowded_basis_alert_bps
        else:
            stress_type = "ORACLE_DECOUPLING"
            is_alert = abs(mark_vs_oracle_bps) >= cfg.h6_alert_mark_oracle_bps

        rows.append(
            {
                "ts_ms": ts_ms,
                "hypothesis": "H6_MARK_ORACLE_STRESS",
                "coin": coin,
                "mid_px": mid_px,
                "mark_px": mark_px,
                "oracle_px": oracle_px,
                "mid_vs_mark_bps": round(mid_vs_mark_bps, 2),
                "mark_vs_oracle_bps": round(mark_vs_oracle_bps, 2),
                "max_disloc_bps": round(max_disloc, 2),
                "funding_apr_pct": round(fund_apr, 1),
                "day_vol_usd": round(day_vol, 2),
                "stress_type": stress_type,
                "alert": is_alert,
                "ret_15m_bps": np.nan,
                "ret_1h_bps": np.nan,
                "ret_4h_bps": np.nan,
            }
        )
    rows.sort(key=lambda r: (-int(r["alert"]), -float(r["max_disloc_bps"])))
    keep_n = max(int(cfg.h6_top_n), sum(1 for r in rows if r["alert"]))
    return rows[:keep_n]


def publish_h6_first(
    latest_path: Path, prev_snapshot: dict[str, Any] | None, perps: dict[str, dict[str, Any]], *, ts_ms: int, cfg: OnChainEventConfig
) -> None:
    """Put the market stress into the last snapshot before the slower sources of the tick answer.

    The circuit breaker lives on H6, which needs nothing but the perp prices: a dead HyperEVM RPC, HLP vault or
    whale scan must not leave it with old ones. ``ts_ms`` and the file time stay old, so the readers of the other
    parts and the freshness monitor still see that the whole scan is late.
    """
    if not perps or not prev_snapshot:
        return
    h6_rows = extract_h6_book_mark_oracle_dislocations(perps, ts_ms=ts_ms, cfg=cfg)
    file_time = latest_path.stat()
    write_json_atomic(latest_path, {**prev_snapshot, "h6_events": h6_rows, "h6_ts_ms": ts_ms})
    os.utime(latest_path, ns=(file_time.st_atime_ns, file_time.st_mtime_ns))
