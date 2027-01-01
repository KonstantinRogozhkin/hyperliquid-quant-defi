#!/usr/bin/env python3
"""Thin CLI entrypoint for the audited Counter-NMR Hedge System (zero real order execution)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Annotated, Any, Literal

import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant.apps.nmr_hedge import (  # noqa: E402
    NmrHedgeConfig,
    compute_live_target_positions,
    default_nmr_hedge_cache_dir,
    fetch_binance_multiyear_panel,
    fetch_bybit_multiyear_panel,
    fetch_live_bybit_panel,
    fetch_live_bybit_tickers,
    load_paper_status,
    run_backtest,
    run_paper_tick,
)
from hl_quant.apps.nmr_hedge.config import BEAR_CTA_MODES, HEDGE_MODES  # noqa: E402
from hl_quant.common import trial_ledger as tl  # noqa: E402

app = typer.Typer(add_completion=False, help="Counter-NMR Hedge System CLI (read-only advice & paper ledger).")

_DEFAULT_RESEARCH_CACHE = ROOT / ".neira" / "research-cache" / "nmr_hedge_v2"


def _validate_modes(
    hedge_mode: str,
    bear_mode: str,
) -> tuple[
    Literal["none", "static", "squeeze_graduated", "funding_gated_proxy", "funding_gated_reserve"],
    Literal["none", "structural_crisis", "legacy_v4_audit"],
]:
    if hedge_mode not in HEDGE_MODES:
        raise typer.BadParameter(f"Unsupported hedge_mode: {hedge_mode!r}; expected one of {HEDGE_MODES}")
    if bear_mode not in BEAR_CTA_MODES:
        raise typer.BadParameter(f"Unsupported bear_mode: {bear_mode!r}; expected one of {BEAR_CTA_MODES}")
    return hedge_mode, bear_mode  # type: ignore[return-value]


def _build_variant_matrix(base: NmrHedgeConfig) -> list[tuple[str, str, NmrHedgeConfig]]:
    """Pre-committed variant matrix including funding-gated proxy & upgraded Bear CTA."""
    from dataclasses import replace

    return [
        ("H0_unhedged", "unhedged NMR baseline", replace(base, nmr_hedge_mode="none", bear_cta_mode="none")),
        ("H1_static_100pct_nmr", "exact token-matched NMR short 100%", replace(base, nmr_hedge_mode="static", nmr_base_hedge_ratio=1.0, bear_cta_mode="none")),
        ("H2a_static_75pct_nmr", "exact token-matched NMR short 75%", replace(base, nmr_hedge_mode="static", nmr_base_hedge_ratio=0.75, bear_cta_mode="none")),
        ("H2c_funding_gated_75pct_proxy", "75% NMR short when f24>=0 else positive-funding BTC/ETH/SOL proxy", replace(base, nmr_hedge_mode="funding_gated_proxy", nmr_base_hedge_ratio=0.75, bear_cta_mode="none")),
        ("H3_squeeze_graduated_100_to_50", "token-matched NMR short 100% -> 50% on rising squeeze only", replace(base, nmr_hedge_mode="squeeze_graduated", nmr_base_hedge_ratio=1.0, nmr_squeeze_min_ratio=0.50, bear_cta_mode="none")),
        ("H4_static_75pct_plus_structural_bear", "75% NMR short + structural crisis Bear CTA (breadth>=2, 3 ATR)", replace(base, nmr_hedge_mode="static", nmr_base_hedge_ratio=0.75, bear_cta_mode="structural_crisis")),
        ("H5_funding_gated_75pct_plus_structural_bear", "funding-gated 75% NMR/proxy + structural crisis Bear CTA", replace(base, nmr_hedge_mode="funding_gated_proxy", nmr_base_hedge_ratio=0.75, bear_cta_mode="structural_crisis")),
        ("H5b_dual_reserve_75pct_plus_structural_bear", "dual-constraint reserve (3x liq, 2x floor) 75% NMR/proxy + $75 proxy band + structural Bear CTA", replace(base, nmr_hedge_mode="funding_gated_reserve", nmr_base_hedge_ratio=0.75, bybit_floor_headroom_mult=2.0, bybit_reserve_proxy_surplus_mult=1.25, nmr_proxy_rebalance_band_usd=75.0, bear_cta_mode="structural_crisis")),
        ("H5c_strict_reserve_75pct_plus_structural_bear", "strict floor-surplus reserve (3x floor) 75% NMR/proxy + $75 proxy band + structural Bear CTA", replace(base, nmr_hedge_mode="funding_gated_reserve", nmr_base_hedge_ratio=0.75, bybit_floor_headroom_mult=3.0, bybit_reserve_proxy_surplus_mult=0.75, nmr_proxy_rebalance_band_usd=75.0, bear_cta_mode="structural_crisis")),
        ("V3_reserve_3x_floor", "forward book nmr_hedge_v3_paper: reserve with 3x headroom above the floor", replace(base, nmr_hedge_mode="funding_gated_reserve", bybit_floor_headroom_mult=3.0, bybit_reserve_proxy_surplus_mult=2.0)),
        ("V3_reserve_3x_floor_price_grid", "forward book nmr_hedge_v3_grid_paper: V3 + price grid on the NMR and the Bear CTA shorts", replace(base, nmr_hedge_mode="funding_gated_reserve", bybit_floor_headroom_mult=3.0, bybit_reserve_proxy_surplus_mult=2.0, grid_steps=6)),
        ("H6_structural_bear_only", "structural crisis Bear CTA only (breadth>=2, 3 ATR)", replace(base, nmr_hedge_mode="none", bear_cta_mode="structural_crisis")),
        ("Audit_Legacy_V4_only", "reproduction of legacy B1_V4 vol-targeted Bear CTA (no NMR short)", replace(base, nmr_hedge_mode="none", bear_cta_mode="legacy_v4_audit")),
    ]


@app.command()
def backtest(
    dataset: Annotated[str, typer.Option("--dataset", help="bybit-3y or binance-6y.")] = "bybit-3y",
    cache_dir: Annotated[Path | None, typer.Option("--cache-dir", help="Research cache directory.")] = None,
    nmr_tokens: Annotated[float, typer.Option("--nmr-tokens")] = 112.16,
    nmr_staked: Annotated[float, typer.Option("--nmr-staked")] = 31.20,
    bybit_usdt: Annotated[float, typer.Option("--bybit-usdt")] = 1_500.0,
    hl_usdt: Annotated[float, typer.Option("--hl-usdt")] = 709.0,
    fee_rt_bps: Annotated[float, typer.Option("--fee-rt-bps")] = 10.0,
    headroom_mult: Annotated[float, typer.Option("--headroom-mult")] = 3.0,
    record_trials: Annotated[bool, typer.Option("--record-trials/--no-record-trials")] = False,
    ledger_path: Annotated[Path | None, typer.Option("--ledger", help="Override trials.jsonl path.")] = None,
    output_json: Annotated[Path | None, typer.Option("--output-json")] = None,
) -> None:
    """Run audited multi-cycle per-venue 4h backtest matrix."""
    cdir = cache_dir or _DEFAULT_RESEARCH_CACHE
    if dataset == "bybit-3y":
        panel = fetch_bybit_multiyear_panel(cdir)
    elif dataset == "binance-6y":
        panel = fetch_binance_multiyear_panel(cdir)
    else:
        raise typer.BadParameter(f"Unsupported dataset: {dataset!r}")

    base = NmrHedgeConfig(
        nmr_total_tokens=nmr_tokens,
        nmr_staked_tokens=nmr_staked,
        bybit_usdt_capital=bybit_usdt,
        hl_usdt_capital=hl_usdt,
        fee_rt_bps=fee_rt_bps,
        bybit_min_squeeze_headroom_mult=headroom_mult,
    )
    results: list[dict[str, Any]] = []
    returns_dir = cdir / f"returns_{dataset}"
    returns_dir.mkdir(parents=True, exist_ok=True)
    session_id = f"nmr_hedge_v2_{dataset}"
    target_ledger = ledger_path or tl.default_ledger_path(ROOT)

    for name, mechanism, v_cfg in _build_variant_matrix(base):
        run_panel = panel
        if dataset == "binance-6y" and v_cfg.nmr_hedge_mode != "none":
            from hl_quant.apps.nmr_hedge import MarketPanel

            # Binance NMRUSDT perpetual only listed on 2023-06-22; avoid simulating pre-listing shorts on spot.
            perp_mask = panel.close_4h.index >= "2023-06-22"
            run_panel = MarketPanel(
                dataset_name="binance_nmr_perp",
                open_4h=panel.open_4h.loc[perp_mask],
                high_4h=panel.high_4h.loc[perp_mask],
                low_4h=panel.low_4h.loc[perp_mask],
                close_4h=panel.close_4h.loc[perp_mask],
                funding_4h=panel.funding_4h.loc[perp_mask],
                notes=("Restricted to NMRUSDT perpetual listing period (>= 2023-06-22) with real funding.",),
                hl_funding_4h=(
                    panel.hl_funding_4h.loc[perp_mask] if panel.hl_funding_4h is not None else None
                ),
            )
        res = run_backtest(run_panel, v_cfg, name=name)
        csv_path = returns_dir / f"{name}_fee{int(fee_rt_bps)}.csv"
        res.daily_returns[["day", "ret"]].to_csv(csv_path, index=False)
        results.append(res.summary)
        if record_trials:
            tl.record_trial(
                target_ledger,
                session_id=session_id,
                return_class="D",
                mechanism=mechanism,
                variant=f"{dataset} fee={fee_rt_bps}bps bybit=${bybit_usdt:.0f} hl=${hl_usdt:.0f} hm={headroom_mult}",
                venue_scope="forward_paper_external",
                verdict="refine" if name != "Audit_Legacy_V4_only" else "drop",
                daily_net_returns=tl.load_daily_returns(csv_path),
            )

    payload = {
        "dataset": dataset,
        "start_utc": panel.start_utc,
        "end_utc": panel.end_utc,
        "bars_4h": panel.n_bars,
        "fee_rt_bps": fee_rt_bps,
        "bybit_usdt_capital": bybit_usdt,
        "hl_usdt_capital": hl_usdt,
        "headroom_mult": headroom_mult,
        "variants": results,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    typer.echo(json.dumps(payload, indent=2))


@app.command()
def advise(
    nmr_tokens: Annotated[float, typer.Option("--nmr-tokens")] = 112.16,
    nmr_staked: Annotated[float, typer.Option("--nmr-staked")] = 31.20,
    bybit_usdt: Annotated[float, typer.Option("--bybit-usdt")] = 1_500.0,
    hl_usdt: Annotated[float, typer.Option("--hl-usdt")] = 709.0,
    hedge_mode: Annotated[str, typer.Option("--hedge-mode")] = "funding_gated_proxy",
    hedge_ratio: Annotated[float, typer.Option("--hedge-ratio")] = 0.75,
    bear_mode: Annotated[str, typer.Option("--bear-mode")] = "structural_crisis",
    headroom_mult: Annotated[float, typer.Option("--headroom-mult")] = 3.0,
    floor_headroom_mult: Annotated[float, typer.Option("--floor-headroom-mult")] = 2.0,
    reserve_proxy_surplus_mult: Annotated[float, typer.Option("--reserve-proxy-surplus-mult")] = 1.25,
    proxy_band_usd: Annotated[float, typer.Option("--proxy-band-usd")] = 15.0,
    current_nmr_short_qty: Annotated[float, typer.Option("--current-nmr-short-qty")] = 0.0,
) -> None:
    """Compute live exact token target ticket using the exact backtest signal engine."""
    h_mode, b_mode = _validate_modes(hedge_mode, bear_mode)
    cfg = NmrHedgeConfig(
        nmr_total_tokens=nmr_tokens,
        nmr_staked_tokens=nmr_staked,
        bybit_usdt_capital=bybit_usdt,
        hl_usdt_capital=hl_usdt,
        nmr_hedge_mode=h_mode,
        nmr_base_hedge_ratio=hedge_ratio,
        nmr_squeeze_min_ratio=min(0.50, hedge_ratio),
        nmr_proxy_rebalance_band_usd=proxy_band_usd,
        bear_cta_mode=b_mode,
        bybit_min_squeeze_headroom_mult=headroom_mult,
        bybit_floor_headroom_mult=floor_headroom_mult,
        bybit_reserve_proxy_surplus_mult=reserve_proxy_surplus_mult,
    )
    panel = fetch_live_bybit_panel(lookback_days=450)
    decision = compute_live_target_positions(
        panel,
        cfg,
        bybit_equity_usd=bybit_usdt,
        hl_equity_usd=hl_usdt,
        current_nmr_short_qty=current_nmr_short_qty,
    )
    tickers = fetch_live_bybit_tickers()
    typer.echo(json.dumps({"decision": decision.to_dict(), "live_tickers": tickers}, indent=2))


@app.command("paper-tick")
def paper_tick(
    cache_dir: Annotated[Path | None, typer.Option("--cache-dir")] = None,
    nmr_tokens: Annotated[float, typer.Option("--nmr-tokens")] = 112.16,
    nmr_staked: Annotated[float | None, typer.Option("--nmr-staked")] = None,
    bybit_usdt: Annotated[float, typer.Option("--bybit-usdt")] = 1_500.0,
    hl_usdt: Annotated[float, typer.Option("--hl-usdt")] = 709.0,
    hedge_mode: Annotated[str, typer.Option("--hedge-mode")] = "funding_gated_proxy",
    hedge_ratio: Annotated[float, typer.Option("--hedge-ratio")] = 0.75,
    bear_mode: Annotated[str, typer.Option("--bear-mode")] = "structural_crisis",
    floor_headroom_mult: Annotated[float, typer.Option("--floor-headroom-mult")] = 2.0,
    reserve_proxy_surplus_mult: Annotated[float, typer.Option("--reserve-proxy-surplus-mult")] = 1.25,
    proxy_band_usd: Annotated[float, typer.Option("--proxy-band-usd")] = 15.0,
    grid_steps: Annotated[int, typer.Option("--grid-steps", help="Steps of the price grid on both shorts, 0 = off")] = 0,
    notify: Annotated[bool, typer.Option("--notify/--no-notify")] = False,
) -> None:
    """Advance the isolated 30-day forward-paper ledger by any newly closed 4h bars."""
    h_mode, b_mode = _validate_modes(hedge_mode, bear_mode)
    resolved_staked = min(31.20, nmr_tokens) if nmr_staked is None else nmr_staked
    cfg = NmrHedgeConfig(
        nmr_total_tokens=nmr_tokens,
        nmr_staked_tokens=resolved_staked,
        bybit_usdt_capital=bybit_usdt,
        hl_usdt_capital=hl_usdt,
        nmr_hedge_mode=h_mode,
        nmr_base_hedge_ratio=hedge_ratio,
        nmr_squeeze_min_ratio=min(0.50, hedge_ratio),
        nmr_proxy_rebalance_band_usd=proxy_band_usd,
        bybit_floor_headroom_mult=floor_headroom_mult,
        bybit_reserve_proxy_surplus_mult=reserve_proxy_surplus_mult,
        grid_steps=grid_steps,
        bear_cta_mode=b_mode,
        cache_dir=cache_dir or default_nmr_hedge_cache_dir(),
    )
    typer.echo(json.dumps(run_paper_tick(cfg, notify=notify), indent=2))


@app.command()
def status(
    cache_dir: Annotated[Path | None, typer.Option("--cache-dir")] = None,
) -> None:
    """Show read-only status of the Counter-NMR forward-paper ledger."""
    cfg = NmrHedgeConfig(cache_dir=cache_dir or default_nmr_hedge_cache_dir())
    typer.echo(json.dumps(load_paper_status(cfg), indent=2))


if __name__ == "__main__":
    app()
