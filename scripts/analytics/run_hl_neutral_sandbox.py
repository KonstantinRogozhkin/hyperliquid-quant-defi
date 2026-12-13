#!/usr/bin/env python3
"""Colab & Docker CLI runner for the Hyperliquid Market-Neutral Strategy Sandbox.

Supports two subcommands:
  - ``fetch-market``: collect public 1h candles + funding from Hyperliquid (and optionally CEX venues)
    into a canonical ``dataset_bundle.parquet`` with graceful geo-block fallback.
  - ``evaluate``: run ``strategy.py`` inside the anti-leakage neutrality sandbox and optionally
    issue a 7-day future-hold verdict.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import typer

HERE = Path(__file__).resolve()
for candidate in (
    HERE.parents[2] / "src" if len(HERE.parents) >= 3 else Path("."),
    HERE.parent,
    Path("/content/src"),
    Path("/content"),
):
    if (candidate / "hl_quant").exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from hl_quant import alpha_families as af  # noqa: E402
from hl_quant import cex_perp_public as cex  # noqa: E402
from hl_quant import hyperliquid as hl  # noqa: E402
from hl_quant import strategy_sandbox as ss  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)

DEFAULT_COINS = "BTC,ETH,SOL,ARB,DOGE,AVAX,LINK,SUI,OP,APT,INJ,TIA,SEI,NEAR,WIF,PEPE"
HOUR_MS = 3_600_000


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _canon_hl_coin(raw: str) -> str:
    token = raw.strip()
    if len(token) >= 2 and token[0] in ("k", "K") and token[1:].isalpha() and token[1:].isupper():
        return "k" + token[1:]
    return token.upper()


def _parse_coins(raw: str) -> list[str]:
    coins = [_canon_hl_coin(c) for c in raw.split(",") if c.strip()]
    if not coins:
        raise typer.BadParameter("at least one coin must be provided")
    return list(dict.fromkeys(coins))


def _collect_hl_coin_frame(
    client: hl.HyperliquidInfoClient,
    coin: str,
    start_ms: int,
    end_candle_ms: int,
    end_fund_ms: int,
    now_ms: int,
) -> pd.DataFrame:
    candles = hl.collect_candles(client, coin, "1h", start_ms, end_candle_ms, now_ms=now_ms).rows
    funding = hl.collect_funding(client, coin, start_ms, end_fund_ms, now_ms=now_ms).rows
    if candles.empty:
        return pd.DataFrame()

    c_df = candles.copy()
    c_df["hour_ms"] = (c_df["open_time_ms"].astype("int64") // HOUR_MS) * HOUR_MS
    c_df = c_df.sort_values("hour_ms").drop_duplicates("hour_ms", keep="last")
    c_df["hl_close"] = c_df["close"].astype(float)
    c_df["hl_open"] = c_df["open"].astype(float) if "open" in c_df.columns else c_df["hl_close"]
    c_df["hl_high"] = c_df["high"].astype(float) if "high" in c_df.columns else c_df["hl_close"]
    c_df["hl_low"] = c_df["low"].astype(float) if "low" in c_df.columns else c_df["hl_close"]
    c_df["hl_notional_usd"] = c_df["hl_close"] * c_df["volume"].astype(float)
    c_df["hl_trades"] = c_df["trade_count"].astype(float) if "trade_count" in c_df.columns else 0.0

    candle_cols = ["hour_ms", "hl_open", "hl_high", "hl_low", "hl_close", "hl_notional_usd", "hl_trades"]
    if not funding.empty:
        f_df = funding.copy()
        f_df["hour_ms"] = (f_df["time_ms"].astype("int64") // HOUR_MS) * HOUR_MS
        f_df["hl_rate_h"] = f_df["funding_rate"].astype(float)
        f_df["hl_premium"] = f_df["premium"].astype(float) if "premium" in f_df.columns else 0.0
        f_df = f_df.groupby("hour_ms", as_index=False)[["hl_rate_h", "hl_premium"]].last()
        merged = c_df[candle_cols].merge(f_df[["hour_ms", "hl_rate_h", "hl_premium"]], on="hour_ms", how="left")
    else:
        merged = c_df[candle_cols].copy()
        merged["hl_rate_h"] = 0.0
        merged["hl_premium"] = 0.0

    merged["hl_rate_h"] = merged["hl_rate_h"].fillna(0.0)
    merged["hl_premium"] = merged["hl_premium"].fillna(0.0)
    merged["hl_fund_next"] = merged["hl_rate_h"].shift(-1).fillna(0.0)
    merged["coin"] = coin
    return merged[
        [
            "hour_ms",
            "coin",
            "hl_open",
            "hl_high",
            "hl_low",
            "hl_close",
            "hl_notional_usd",
            "hl_trades",
            "hl_rate_h",
            "hl_premium",
            "hl_fund_next",
        ]
    ]


def _compute_cex_funding_columns(k_df: pd.DataFrame, f_df: pd.DataFrame, venue: str) -> pd.DataFrame:
    """Attach smooth hourly-equivalent ``*_rate_h`` signal and discrete ``*_fund_next`` settlement."""
    out = k_df[["hour_ms", f"{venue}_close", f"{venue}_notional_usd"]].sort_values("hour_ms").copy()
    if f_df.empty:
        out[f"{venue}_rate_h"] = 0.0
        out[f"{venue}_fund_next"] = 0.0
        return out

    f_clean = f_df.copy()
    f_clean["hour_ms"] = (f_clean["time_ms"].astype("int64") // HOUR_MS) * HOUR_MS
    f_clean = f_clean.groupby("hour_ms", as_index=False)[["funding_rate"]].last().sort_values("hour_ms")

    diffs_h = f_clean["hour_ms"].diff().dropna() / float(HOUR_MS)
    pos_diffs = diffs_h[diffs_h > 0]
    interval_h = float(pos_diffs.median()) if not pos_diffs.empty else 8.0
    interval_h = max(1.0, min(24.0, interval_h))

    f_clean[f"{venue}_settled"] = f_clean["funding_rate"].astype(float)
    f_clean[f"{venue}_rate_h_obs"] = f_clean[f"{venue}_settled"] / interval_h

    merged = out.merge(
        f_clean[["hour_ms", f"{venue}_settled", f"{venue}_rate_h_obs"]],
        on="hour_ms",
        how="left",
    )
    merged[f"{venue}_rate_h"] = merged[f"{venue}_rate_h_obs"].ffill().fillna(0.0)
    merged[f"{venue}_fund_next"] = merged[f"{venue}_settled"].fillna(0.0).shift(-1).fillna(0.0)
    return merged[["hour_ms", f"{venue}_close", f"{venue}_notional_usd", f"{venue}_rate_h", f"{venue}_fund_next"]]


def _attach_cex_venue(
    bundle: pd.DataFrame,
    venue: str,
    coins: list[str],
    start_ms: int,
    end_ms: int,
    now_ms: int,
) -> tuple[pd.DataFrame, bool]:
    base_url = {
        "binance": cex.BINANCE_FAPI,
        "bybit": cex.BYBIT_API,
        "okx": cex.OKX_API,
    }[venue]
    rows: list[pd.DataFrame] = []
    try:
        with cex.PublicGetClient(base_url=base_url) as client:
            for coin in coins:
                sym = f"{coin}-USDT-SWAP" if venue == "okx" else f"{coin}USDT"
                try:
                    k_res = cex.collect_klines_1h(client, venue, sym, start_ms, end_ms, now_ms=now_ms).rows
                    f_res = cex.collect_funding(client, venue, sym, start_ms, end_ms, now_ms=now_ms).rows
                except Exception:
                    continue
                if k_res.empty:
                    continue
                k_df = k_res.copy()
                k_df["hour_ms"] = (k_df["open_time_ms"].astype("int64") // HOUR_MS) * HOUR_MS
                k_df = k_df.sort_values("hour_ms").drop_duplicates("hour_ms", keep="last")
                k_df[f"{venue}_close"] = k_df["close"].astype(float)
                k_df[f"{venue}_notional_usd"] = k_df[f"{venue}_close"] * k_df["volume"].astype(float)
                m = _compute_cex_funding_columns(k_df, f_res, venue)
                m["coin"] = coin
                rows.append(m)
    except Exception:
        return bundle, False

    if not rows:
        return bundle, False
    cex_df = pd.concat(rows, ignore_index=True)
    merged = bundle.merge(cex_df, on=["hour_ms", "coin"], how="left")
    return merged, True


@app.command("fetch-market")
def fetch_market(
    output: Path = typer.Option(..., help="Output path for dataset_bundle.parquet"),
    coins: str = typer.Option(DEFAULT_COINS, help="Comma-separated coin list"),
    days: int = typer.Option(90, min=2, max=365, help="Lookback window in days"),
    include_cex: bool = typer.Option(False, help="Also attempt public Binance/Bybit/OKX collectors"),
    testnet: bool = typer.Option(False, help="Use Hyperliquid Testnet info API"),
) -> None:
    """Fetch public hourly market data into ``dataset_bundle.parquet``."""
    coin_list = _parse_coins(coins)
    now_ms = hl.current_time_ms()
    latest_hour = now_ms - (now_ms % HOUR_MS)
    start_ms = latest_hour - days * 24 * HOUR_MS
    end_candle_ms = latest_hour - 1
    end_fund_ms = latest_hour
    base_url = hl.TESTNET_INFO_URL if testnet else hl.MAINNET_INFO_URL

    frames: list[pd.DataFrame] = []
    with hl.HyperliquidInfoClient(base_url=base_url) as client:
        for coin in coin_list:
            df = _collect_hl_coin_frame(client, coin, start_ms, end_candle_ms, end_fund_ms, now_ms)
            if not df.empty:
                frames.append(df)

    if not frames:
        raise typer.Exit(code=1)

    bundle = pd.concat(frames, ignore_index=True).sort_values(["hour_ms", "coin"]).reset_index(drop=True)
    venues_ok = ["hyperliquid"]
    venues_skipped: list[str] = []

    if include_cex:
        for venue in ("bybit", "binance", "okx"):
            bundle, ok = _attach_cex_venue(bundle, venue, coin_list, start_ms, end_candle_ms, now_ms)
            if ok:
                venues_ok.append(venue)
            else:
                venues_skipped.append(venue)

    output.parent.mkdir(parents=True, exist_ok=True)
    bundle.to_parquet(output, index=False)
    summary = {
        "output": str(output),
        "data_sha256": _sha256_file(output),
        "coins": sorted(bundle["coin"].unique().tolist()),
        "hours": int(bundle["hour_ms"].nunique()),
        "rows": int(len(bundle)),
        "venues_ok": venues_ok,
        "venues_skipped": venues_skipped,
    }
    typer.echo(json.dumps(summary, indent=2))


@app.command("evaluate")
def evaluate(
    bundle: Path = typer.Option(..., exists=True, readable=True, help="Path to dataset_bundle.parquet"),
    strategy: Path = typer.Option(..., exists=True, readable=True, help="Path to strategy.py"),
    config_json: str = typer.Option("{}", help="JSON config object passed to generate_weights"),
    mode: str | None = typer.Option(None, help="Override STRATEGY_MODE (hl_single_venue | cross_venue)"),
    eval_start_ms: int | None = typer.Option(None, help="Evaluation slice start timestamp (ms)"),
    eval_end_ms: int | None = typer.Option(None, help="Evaluation slice end timestamp (ms)"),
    forward_judge: bool = typer.Option(False, help="Run 7-day forward hold verdict on the report"),
    min_forward_hours: int | None = typer.Option(
        None,
        min=24,
        help="Override minimum required forward hours for --forward-judge (default 144 for 7d; e.g. 288 for 14d)",
    ),
    submitted_at_ms: int | None = typer.Option(
        None,
        help="UTC epoch ms when the candidate strategy was frozen/submitted (must be <= eval_start_ms)",
    ),
    existing_returns: Path | None = typer.Option(
        None,
        exists=True,
        readable=True,
        help="Optional parquet/csv of existing portfolio hourly returns indexed by hour_ms for correlation gating",
    ),
    deep_gates: bool = typer.Option(False, help="Enforce deep stability, gross, 10bp, lag+2h, LOCO, and OOU gates"),
    oou_bundle: Path | None = typer.Option(None, exists=True, readable=True, help="Optional held-out OOU dataset_bundle.parquet"),
    save_series: Path | None = typer.Option(None, help="Optional output .npz path for hourly returns and weights"),
    output: Path | None = typer.Option(None, help="Optional JSON output file"),
) -> None:
    """Evaluate ``strategy.py`` inside the anti-leakage neutrality sandbox."""
    cfg: dict[str, Any] = json.loads(config_json)
    if not isinstance(cfg, dict):
        raise typer.BadParameter("--config-json must decode to a JSON object")

    df = pd.read_parquet(bundle)
    market = af.build_wide_market(df)
    oou_market = af.build_wide_market(pd.read_parquet(oou_bundle)) if oou_bundle is not None else None
    source = strategy.read_text(encoding="utf-8")

    report, stressed_ret, weights_slice = ss.evaluate_strategy_full(
        source,
        market,
        config=cfg,
        mode=mode,
        eval_start_ms=eval_start_ms,
        eval_end_ms=eval_end_ms,
        deep_gates=ss.DeepQualityGates() if deep_gates else None,
        oou_market=oou_market,
    )

    data_sha256 = _sha256_file(bundle)
    config_sha256 = hashlib.sha256(
        json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload: dict[str, Any] = {
        "data_sha256": data_sha256,
        "config_sha256": config_sha256,
        "report": report.to_dict(),
    }
    if save_series is not None:
        import numpy as np

        save_series.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            save_series,
            hours_ms=stressed_ret.index.to_numpy(dtype=np.int64),
            returns=stressed_ret.to_numpy(dtype=np.float32),
            coins=np.asarray([str(c) for c in weights_slice.columns], dtype=str),
            weights=weights_slice.to_numpy(dtype=np.float32),
        )
        payload["series_path"] = str(save_series)
    if forward_judge:
        existing_df: pd.DataFrame | None = None
        if existing_returns is not None:
            if existing_returns.suffix.lower() == ".csv":
                existing_df = pd.read_csv(existing_returns, index_col=0)
            else:
                existing_df = pd.read_parquet(existing_returns)
            if "hour_ms" in existing_df.columns:
                existing_df = existing_df.set_index("hour_ms")
        prov = (
            ss.ForwardProvenance(
                code_sha256=report.code_sha256,
                data_sha256=data_sha256,
                config_sha256=config_sha256,
                submitted_at_ms=int(submitted_at_ms),
            )
            if submitted_at_ms is not None
            else None
        )
        thresholds = (
            ss.ForwardVerdictThresholds(min_forward_hours=int(min_forward_hours))
            if min_forward_hours is not None
            else ss.ForwardVerdictThresholds()
        )
        verdict = ss.judge_forward_hold(
            report,
            stressed_returns=stressed_ret,
            existing_returns=existing_df,
            provenance=prov,
            thresholds=thresholds,
        )
        payload["forward_verdict"] = verdict.to_dict()

    rendered = json.dumps(payload, indent=2, sort_keys=True)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    typer.echo(rendered)


if __name__ == "__main__":
    app()
