#!/usr/bin/env python3
"""Validate a neutral alpha candidate against the 5-gate OOU & causality bar."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant.alpha.rl_oou_validator import (  # noqa: E402
    RLCandidateGatePolicy,
    WeightGeneratorFn,
    evaluate_alpha_candidate,
)
from hl_quant.hl_rl_alpha_ensemble import (  # noqa: E402
    compute_crowded_shock_rev12_weights,
    compute_divergence_activity_staggered_weights,
    compute_funding_breadth_risk_weights,
    compute_funding_factor_residual_weights,
    compute_rl_alpha_ensemble_weights,
)

app = typer.Typer(add_completion=False, help=__doc__)

BUILTIN_CANDIDATES: dict[str, WeightGeneratorFn] = {
    "crowded_shock_rev12": compute_crowded_shock_rev12_weights,
    "funding_breadth_risk": compute_funding_breadth_risk_weights,
    "funding_factor_residual": compute_funding_factor_residual_weights,
    "divergence_activity_staggered": compute_divergence_activity_staggered_weights,
    "rl_alpha_ensemble": lambda c, r, n: compute_rl_alpha_ensemble_weights(c, r, n)[0],
}


def _load_wide_from_xsec_cache(cache_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build closed hourly ``(close, rate, notional)`` wide DataFrames from local xsec caches."""
    from hl_quant.hl_rl_alpha_ensemble import _build_live_wide_frames
    from hl_quant.hl_xsec_alpha_paper import DEFAULT_XS_BLACKLISTED_COINS

    bl_upper = {str(c).strip().upper() for c in DEFAULT_XS_BLACKLISTED_COINS}
    candle_dir = cache_root / "xsec_candle_cache"
    funding_dir = cache_root / "xsec_funding_cache"
    candles_by_coin: dict[str, list[dict[str, Any]]] = {}
    funding_by_coin: dict[str, list[dict[str, Any]]] = {}
    if candle_dir.is_dir():
        for fp in sorted(candle_dir.glob("*.json")):
            if fp.name.endswith(".statarb_hist.json"):
                continue
            coin = fp.stem
            if coin.upper() in bl_upper:
                continue
            try:
                raw = json.loads(fp.read_text(encoding="utf-8"))
                rows = (raw.get("rows") or raw.get("candles")) if isinstance(raw, dict) else raw
                if isinstance(rows, list) and rows:
                    candles_by_coin[coin] = [r for r in rows if isinstance(r, dict)]
            except Exception:
                continue
    if funding_dir.is_dir():
        for fp in sorted(funding_dir.glob("*.json")):
            coin = fp.stem
            try:
                raw = json.loads(fp.read_text(encoding="utf-8"))
                rows = (raw.get("rows") or raw.get("history")) if isinstance(raw, dict) else raw
                if isinstance(rows, list) and rows:
                    funding_by_coin[coin] = [r for r in rows if isinstance(r, dict)]
            except Exception:
                continue
    now_ms = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    return _build_live_wide_frames(
        candles_by_coin,
        funding_by_coin,
        eligible_coins=sorted(candles_by_coin.keys()),
        now_ms=now_ms,
    )


@app.command()
def main(
    candidate: str = typer.Option(
        "rl_alpha_ensemble",
        help="Built-in candidate name (" + ", ".join(sorted(BUILTIN_CANDIDATES)) + ")",
    ),
    data_root: Path = typer.Option(
        ROOT / "data/paper",
        help="Paper data root containing xsec_candle_cache/ and xsec_funding_cache/",
    ),
    min_oou_coins: int = typer.Option(20, help="Minimum required OOU coins"),
    cost_bps: float = typer.Option(5.0, help="One-way turnover cost bps"),
    require_orthogonality: bool = typer.Option(
        True,
        "--require-orthogonality/--no-require-orthogonality",
        help="Require daily correlation < 0.30 against live 4-champion ensemble",
    ),
    output_json: Path | None = typer.Option(None, help="Optional path to write JSON verdict"),
) -> None:
    if candidate not in BUILTIN_CANDIDATES:
        raise typer.BadParameter(f"Unknown candidate {candidate!r}; choices: {sorted(BUILTIN_CANDIDATES)}")
    close_df, rate_df, notional_df = _load_wide_from_xsec_cache(data_root)
    if close_df.empty:
        raise typer.Exit(code=2)
    policy = RLCandidateGatePolicy(
        cost_bps=cost_bps,
        min_oou_coins=min_oou_coins,
        require_orthogonality_check=require_orthogonality and candidate != "rl_alpha_ensemble",
    )
    verdict = evaluate_alpha_candidate(
        candidate,
        BUILTIN_CANDIDATES[candidate],
        close_df,
        rate_df,
        notional_df,
        policy=policy,
    )
    payload = json.dumps(verdict.to_dict(), indent=2, sort_keys=True)
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(payload + "\n", encoding="utf-8")
    typer.echo(payload)


if __name__ == "__main__":
    app()
