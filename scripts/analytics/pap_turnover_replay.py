"""Compare 6h, selective 6h and 12h PAP on one historical HyperCore panel.

Run from the repository root with .venv/bin/python scripts/analytics/pap_turnover_replay.py PANEL.parquet.
Retrospective only: current active registry, no historical quarantine or graduation,
fixed OI/spread, no DVOL history. Mark open positions at the end of the sample.
"""

from __future__ import annotations

import argparse
import sys
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from hl_quant import alpha_families as af, hl_promoted_alpha_pool as pool, strategy_sandbox as sandbox  # noqa: E402
from hl_quant import hl_promoted_alpha_pool_paper as pap  # noqa: E402
from hl_quant.alpha.xsec.config import MS_PER_HOUR  # noqa: E402
from hl_quant.portfolio.promoted_pool_allocation import select_ensemble  # noqa: E402


def composite_signals(m: af.WideMarket, start: int) -> dict[int, dict[str, float]]:
    reg = pool.load_promoted_alpha_registry()
    active = {e.public_id: e for e in reg.models if e.status == "active"}
    if reg.integrity_errors or not active:
        raise ValueError("Need a verified, non-empty PAP registry")
    weights = {}
    returns = {}
    for pid, entry in active.items():
        raw, mode = sandbox.run_strategy_on_wide_market(entry.source, m, config=entry.config, timeout_seconds=25)
        if mode != "hl_single_venue":
            raise ValueError(mode)
        w = sandbox._normalize_weights(raw, m, active_mode=mode, enforce_liquid_mask=False)
        w = w.div(w.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
        weights[pid] = w.to_numpy()
        returns[pid] = af.simulate_hl_single_venue(
            m, w, one_way_cost_bps=reg.policy.tracker_turnover_cost_bps
        ).ret.to_numpy()
    result = {}
    for i in range(start, len(m.hours), 6):
        candidates = {p: dict(zip(m.coins, w[i], strict=True)) for p, w in weights.items() if np.abs(w[i]).sum() > 0.99}
        tracker = {}
        for p in candidates:
            # Use only settled historical observations for the live score proxy.
            r = returns[p][start : max(start, i - 1)]
            n = len(r)
            sd = pool._risk_scale(r) if n >= 24 else 0
            sr = float(r.mean() / sd) * math.sqrt(8760) if sd > 1e-12 else None
            tracker[p] = dict(
                obs_count=n,
                live_effective_hours=n,
                live_tstat=pool.live_tstat(sr, n),
                live_sharpe=sr,
                ret_hist=r.tolist(),
            )
        shares, _ = select_ensemble(
            candidates,
            tracker,
            reg.policy,
            prune=True,
            directions={p: e.direction for p, e in active.items()},
            priority_scores={p: e.metrics.get("oou_stressed_sharpe", 0) for p, e in active.items()},
        )
        if not shares:
            raise ValueError(f"No model signals at {m.hours[i]}")
        result[i] = {c: sum(s * candidates[p][c] for p, s in shares.items()) for c in m.coins}
    return result


def replay(m: af.WideMarket, start: int, signals: dict[int, dict[str, float]], interval: int, selective: bool):
    cfg = pap.default_promoted_alpha_pool_config(
        rebalance_interval_hours=interval,
        idle_cash_lending_apr_pct=0.0,
        selective_rotations=selective,
    )
    daily = m.hl_notional.rolling(24).sum().to_numpy()
    closes = m.hl_close.to_numpy()
    rates = m.hl_rate_h.to_numpy()
    candles = {
        c: [{"t": int(t), "c": float(v)} for t, v in zip(m.hours, closes[:, j], strict=True)]
        for j, c in enumerate(m.coins)
    }
    ticks = []
    filtered = 0
    # Substitute only the historical signal source. Run the paper planner, stops,
    # fills, funding settlement and accounting in a disposable isolated ledger.
    with (
        TemporaryDirectory() as root,
        patch("hl_quant.apps.xsec.signals.evaluate_promoted_alpha_pool_snapshot") as snapshot,
    ):
        for i in range(start, len(m.hours)):
            now = int(m.hours[i])
            ctxs = {
                c: dict(
                    mark_px=closes[i - 1, j],
                    day_vol_usd=daily[i - 1, j],
                    oi_usd=20_000_000.0,
                    impact_spread_bps=6.0,
                    funding_apr_pct=rates[i - 1, j] * 876000,
                )
                for j, c in enumerate(m.coins)
            }
            fund = {c: [{"time": now, "fundingRate": float(rates[i, j])}] for j, c in enumerate(m.coins)}
            batch = signals[i - (i - start) % 6]
            snapshot.side_effect = lambda *args, eligible_coins, batch=batch, **kwargs: pool.PromotedAlphaPoolSnapshot(
                weights={c: batch[c] for c in eligible_coins if abs(batch[c]) > 1e-8},
                alpha_bps_by_coin={},
                total_models=0,
                active_models=0,
                quarantined_models=0,
                retired_models=0,
                tier_counts={},
                internal_netting_pct=0,
                bars_used=0,
                coins_used=len(eligible_coins),
                last_replenished_date_utc=None,
                registry_updated_at_utc=None,
                model_summaries=[],
                integrity_errors=[],
            )
            result = pap.run_promoted_alpha_pool_paper_tick(
                state_dir=Path(root) / "paper",
                cfg=cfg,
                now_ms=now,
                live_ctxs=ctxs,
                funding_by_coin=fund,
                candles_by_coin={c: bars[i - 192 : i] for c, bars in candles.items()},
            )
            snapshot.reset_mock()
            tick = result["tick"]
            ticks.append(tick)
            filtered += int(
                tick["did_rebalance"] and bool(result["state"]["last_signal_meta"].get("pap_filtered_coins"))
            )
    df = pd.DataFrame(ticks)
    return dict(
        interval_hours=interval,
        selective=selective,
        filtered_rebalances=filtered,
        turnover_usd=float(df.rebalance_turnover_usd.sum()),
        costs_usd=float(df.tick_costs_usd.sum()),
        net_pct=float((df.equity_usd.iloc[-1] / cfg.starting_capital_usd - 1) * 100),
        max_dd_pct=result["state"]["max_dd_pct"],
        max_abs_delta_pct=float(df.net_delta_pct.abs().max()),
        max_abs_beta=float(df.net_btc_beta.abs().max()),
        mean_gross=float(df.gross_leverage.mean()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--hours", type=int, default=720)
    parser.add_argument(
        "--end-offset-hours", type=int, default=0, help="Exclude the last N hours for an earlier window"
    )
    args = parser.parse_args()
    if args.end_offset_hours < 0:
        parser.error("--end-offset-hours must be nonnegative")
    panel = pd.read_parquet(args.panel)
    m = af.build_wide_market(panel[panel.hour_ms <= panel.hour_ms.max() - args.end_offset_hours * MS_PER_HOUR])
    start = len(m.hours) - args.hours
    if (
        args.hours < 12
        or start < 720
        or "BTC" not in m.coins
        or not np.all(np.diff(m.hours) == MS_PER_HOUR)
        or any(not np.isfinite(v.to_numpy()).all() for v in [m.hl_close, m.hl_notional, m.hl_rate_h])
    ):
        raise ValueError("Need complete hourly HL data with BTC and at least 720 prior hours for warm-up")
    signals = composite_signals(m, start)
    print(
        json.dumps(
            {
                "assumptions": "Current active models, no graduation or quarantine, $20M OI, 6 bps spread, no DVOL history, open positions marked",
                "assets": len(m.coins),
                "start_ms": int(m.hours[start]),
                "end_ms": int(m.hours[-1]),
                "scenarios": [replay(m, start, signals, h, s) for h, s in [(6, False), (6, True), (12, False)]],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
