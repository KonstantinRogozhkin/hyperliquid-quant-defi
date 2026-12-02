#!/usr/bin/env python3
"""Run one read-only HyperCore Stat-Arb Pairs Mean-Reversion paper tick."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import httpx
import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant import hl_stat_arb_paper as sa  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


def _resolve_live_tier0_apr_pct(data_root: Path, fallback: float = 11.24) -> float:
    """Resolve live Tier-0 lending APR (%) from hl_hyperevm_defi/snapshot.json, falling back to ``fallback``."""
    snap_path = data_root / "hl_hyperevm_defi" / "snapshot.json"
    if not snap_path.is_file():
        return fallback
    try:
        doc = json.loads(snap_path.read_text(encoding="utf-8"))
    except Exception:
        return fallback
    if not isinstance(doc, dict):
        return fallback
    cands: list[float] = []
    for k in ("tier0_lending_apr_pct", "best_tier0_apr_pct", "lending_apr_pct"):
        v = sa._f(doc.get(k), 0.0)
        if 0.0 < v <= 25.0:
            cands.append(v)
    inputs = doc.get("inputs") if isinstance(doc.get("inputs"), dict) else {}
    for apy_k in ("morpho_feusd_apy_pct", "hyperlend_usdc_apy_pct", "felix_usdc_apy_pct"):
        v = sa._f(inputs.get(apy_k), 0.0)
        if 0.0 < v <= 25.0:
            cands.append(v)
    if cands:
        return round(max(cands), 4)
    return fallback


@app.command()
def main(
    state_dir: Path = typer.Option(ROOT / "data/paper/hl_stat_arb_paper", help="Stat-Arb paper state directory"),
    max_entry_z: float = typer.Option(2.75, help="Upper |z| entry cap (0 disables) to skip runaway trends near stop_z"),
    exit_z: float = typer.Option(0.10, help="Take-profit |z| threshold"),
    stop_z: float = typer.Option(3.1, help="Stop-loss |z| threshold"),
    stop_cooldown_hours: float = typer.Option(24.0, help="Cooldown hours blocking same-pair re-entry after stop_z"),
    min_half_life_hours: float = typer.Option(6.0, help="Minimum OU AR(1) mean-reversion half-life (hours)"),
    max_half_life_hours: float = typer.Option(72.0, help="Maximum OU AR(1) mean-reversion half-life (hours)"),
    use_beta_neutral_sizing: bool = typer.Option(True, help="Use Kalman hedge ratio beta in [0.5, 2.0] for spread & leg sizing"),
    enable_stationarity_filter: bool = typer.Option(True, help="Require ADF <= -2.86 or Hurst <= 0.45 before entry"),
    max_adf_tstat: float = typer.Option(-2.86, help="Max ADF t-statistic for stationary spread entry"),
    max_hurst: float = typer.Option(0.45, help="Max Hurst exponent for mean-reverting spread entry"),
    max_funding_drag_share: float = typer.Option(0.25, help="Max fraction of expected convergence PnL eaten by negative funding"),
    max_adverse_funding_apr_pct: float = typer.Option(10.0, help="Max annualized net adverse funding drag (% APR)"),
    time_stop_half_life_mult: float = typer.Option(2.5, help="Exit if hours_held > mult * entry_half_life_hours"),
    one_way_cost_bps: float = typer.Option(1.5, help="One-way execution cost bps fallback (passive HyperCore ALO 1.5 bps)"),
    use_alo_maker: bool = typer.Option(True, help="Route Stat-Arb entry/exit legs through Post-Only ALO Maker quotes"),
    maker_fee_bps: float = typer.Option(1.5, help="HyperCore ALO maker fee bps"),
    enable_cointegration_break_exit: bool = typer.Option(True, help="Exit open pairs if stationarity breaks (ADF & Hurst break)"),
    enable_vol_jump_exit: bool = typer.Option(True, help="Exit open pairs on sharp rolling spread volatility jump"),
    vol_jump_exit_mult: float = typer.Option(2.5, help="Rolling spread-diff volatility jump multiplier triggering exit"),
    enable_vol_scaled_sizing: bool = typer.Option(True, help="Scale pair slot notional inversely by spread volatility"),
    target_spread_vol: float = typer.Option(0.015, help="Target spread log-ratio std for 1.0x slot sizing"),
    min_tp_cost_mult: float = typer.Option(2.0, help="Require gross edge/PnL > N x round-trip cost for entry & TP band exits"),
    idle_cash_lending_apr_pct: float | None = typer.Option(None, help="Tier-0 USDC lending sweep APR (%) on swept idle cash (None = resolve live from hl_hyperevm_defi/snapshot.json, fallback 11.24)"),
    treasury_margin_buffer_share: float = typer.Option(0.10, help="Max hot-cash margin buffer share retained when positions are open"),
    max_slots: int = typer.Option(6, help="Maximum concurrent Stat-Arb pair slots"),
    slot_equity_frac: float = typer.Option(0.12, help="Per-slot equity fraction (> 0 overrides fixed slot_notional_usd)"),
    blacklisted_pairs: str = typer.Option("HYPE/SOL", help="Comma-separated blacklisted pairs"),
    max_loss_bps: float = typer.Option(150.0, help="Hard MAE stop-loss on open pair (bps of avg leg notional)"),
    min_take_profit_roe_bps: float = typer.Option(18.0, help="Minimum ROE hurdle (bps) before mean_reverted exit / entry"),
    enable_vol_parity_sizing: bool = typer.Option(True, help="Normalize pair slot notional inversely to 14d realized spread vol across universe"),
    enable_breakout_divergence_filter: bool = typer.Option(True, help="Skip entries fading a violent single-leg directional breakout"),
    max_drift_divergence_ann_pct: float = typer.Option(50.0, help="Max annualized log-return drift divergence (%) between pair legs"),
) -> None:
    bl_tuple = tuple(p.strip().upper() for p in blacklisted_pairs.split(",") if p.strip())
    eff_tier0_apr = (
        float(idle_cash_lending_apr_pct)
        if idle_cash_lending_apr_pct is not None
        else _resolve_live_tier0_apr_pct(state_dir.parent, fallback=11.24)
    )
    cfg = sa.StatArbPaperConfig(
        max_entry_z=max_entry_z,
        exit_z=exit_z,
        stop_z=stop_z,
        stop_cooldown_hours=stop_cooldown_hours,
        min_half_life_hours=min_half_life_hours,
        max_half_life_hours=max_half_life_hours,
        use_beta_neutral_sizing=use_beta_neutral_sizing,
        enable_stationarity_filter=enable_stationarity_filter,
        max_adf_tstat=max_adf_tstat,
        max_hurst=max_hurst,
        max_funding_drag_share=max_funding_drag_share,
        max_adverse_funding_apr_pct=max_adverse_funding_apr_pct,
        time_stop_half_life_mult=time_stop_half_life_mult,
        one_way_cost_bps=one_way_cost_bps,
        use_alo_maker=use_alo_maker,
        maker_fee_bps=maker_fee_bps,
        enable_cointegration_break_exit=enable_cointegration_break_exit,
        enable_vol_jump_exit=enable_vol_jump_exit,
        vol_jump_exit_mult=vol_jump_exit_mult,
        enable_vol_scaled_sizing=enable_vol_scaled_sizing,
        target_spread_vol=target_spread_vol,
        max_vol_scale=1.35 if enable_vol_parity_sizing else 1.0,
        enable_vol_parity_sizing=enable_vol_parity_sizing,
        enable_breakout_divergence_filter=enable_breakout_divergence_filter,
        min_tp_cost_mult=min_tp_cost_mult,
        idle_cash_lending_apr_pct=eff_tier0_apr,
        treasury_margin_buffer_share=treasury_margin_buffer_share,
        min_cash_buffer_share=0.10,
        max_slots=max_slots,
        slot_equity_frac=slot_equity_frac,
        blacklisted_pairs=bl_tuple,
        max_loss_bps=max_loss_bps,
        min_take_profit_roe_bps=min_take_profit_roe_bps,
        max_drift_divergence_ann_pct=max_drift_divergence_ann_pct,
    )
    with httpx.Client(timeout=20.0) as client:
        res = sa.run_stat_arb_paper_tick(client, state_dir=state_dir, cfg=cfg)
    st = res.get("state") or {}
    typer.echo(
        json.dumps(
            {
                "status": res.get("status"),
                "equity_usd": st.get("equity_usd"),
                "open_pairs": len(st.get("positions") or {}),
                "trades_this_tick": len(res.get("trades_this_tick") or []),
            }
        )
    )


if __name__ == "__main__":
    app()
