#!/usr/bin/env python3
"""Run 60-90d historical Spot+Perp A/B backtest comparing Baseline vs Wave 7 protections."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant.common.http import make_client  # noqa: E402
from hl_quant.hl_spot_perp_arb import fetch_hlp_vault_summary  # noqa: E402
from hl_quant.hl_spot_perp_backtest import compare_baseline_vs_wave7, fetch_historical_funding_series  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Historical 60-90d Spot+Perp Baseline vs Wave 7 backtest")
    ap.add_argument("--coins", default="BTC,ETH,SOL,HYPE,PAXG,ZEC")
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--hlp-apr", type=float, default=None, help="Override HLP APR pct (default: live HLP APR)")
    ap.add_argument("--out-json", default="data/hl_spot_perp_backtest/latest.json")
    args = ap.parse_args()

    coins = [c.strip() for c in str(args.coins).split(",") if c.strip()]
    with make_client(timeout=25.0, retries=2) as client:
        series = fetch_historical_funding_series(client, coins, lookback_days=int(args.days))
        hlp_apr = float(args.hlp_apr) if args.hlp_apr is not None else fetch_hlp_vault_summary(client)[0]

    res = compare_baseline_vs_wave7(series, hlp_apr_pct=hlp_apr)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(res, indent=2), encoding="utf-8")
    tmp.replace(out_path)

    b, w, d = res["baseline"], res["wave7"], res["deltas"]
    print(f"Historical {args.days}d Backtest ({', '.join(res['coins'])}) · HLP APR={hlp_apr:.2f}%")
    print(f"Baseline: return={b['total_return_pct']:+.3f}% ({b['ann_apr_pct']:+.2f}% APR) · Sharpe={b['sharpe']:.2f} · MaxDD={b['max_dd_pct']:.3f}% · HitRate={b['payback_hit_rate_pct']:.1f}% ({b['paid_back_trades']}/{b['closed_trades']}) · Fees=${b['total_fees_usd']:.2f} · HLP=${b['hlp_yield_usd']:.2f}")
    print(f"Wave 7:   return={w['total_return_pct']:+.3f}% ({w['ann_apr_pct']:+.2f}% APR) · Sharpe={w['sharpe']:.2f} · MaxDD={w['max_dd_pct']:.3f}% · HitRate={w['payback_hit_rate_pct']:.1f}% ({w['paid_back_trades']}/{w['closed_trades']}) · Fees=${w['total_fees_usd']:.2f} · HLP=${w['hlp_yield_usd']:.2f}")
    print(f"Deltas:   APR {d['ann_apr_diff_pct']:+.2f}% · HitRate {d['payback_hit_rate_diff_pct']:+.1f}% · Fee Savings ${d['fee_savings_usd']:+.2f} · HLP Gain ${d['hlp_yield_gain_usd']:+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
