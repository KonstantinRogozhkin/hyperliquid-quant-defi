"""Cross-Sectional Funding Decoupling + Variance-Ratio Paper Sleeve (HyperCore LIQ30, 1h EMA).

The live numbers are not evidence of an edge: the target EMA is fed back through the projection, so the book
depends on its launch date. In an 18-month replay on Hyperliquid funding NFRC alone made money and the variance
ratio did not; the ``nfrc_linear`` shadow book tests that forward (``docs/reports/xs-funding-vr-deep-test.md``).

Signal composite (50/50 winsorized z-scores):
  1. **Spot-vs-Perp Funding Decoupling (``NFRC_30d``, 50%):** ``-corr_30d(resid_8h, fund_8h)`` —
     longs spot-led rallies with muted/falling funding and shorts fragile leveraged perp-FOMO chases.
     Needs Hyperliquid's own funding: on Binance funding it ranks coins differently.
  2. **Multi-Horizon Variance Ratio (``VR_14d``, 50%):** ``0.5 * (log(Var_4h/(4*Var_1h)) + log(Var_8h/(8*Var_1h)))``
     on 14d BTC-residual hourly returns — longs informed persistent order flow and shorts choppy
     mean-reverting stop-hunt regimes.

Reuses the battle-tested accounting, realized ``fundingHistory`` settlement, two-stage NAV sanity
guard, post-deadband neutrality projection, and Tier-0 reserve sweep engine from
:mod:`hl_quant.hl_xsec_alpha_paper`.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx

from hl_quant import hl_xsec_alpha_paper as xsec

STRATEGY_ID = "xs_funding_vr_paper"


def default_xs_funding_vr_config(
    *,
    starting_capital_usd: float = 50_000.0,
    target_gross_leverage: float = 1.50,
    per_leg_margin_leverage: float = 3.0,
    min_oi_usd: float = 6_000_000.0,
    min_day_vol_usd: float = 5_000_000.0,
    max_impact_spread_bps: float = 20.0,
    min_active_coins: int = 10,
    max_single_coin_weight: float = 0.12,
    rebalance_interval_hours: float = 1.0,
    nfrc_weight: float = 0.50,
    nfrc_horizon_hours: int = 8,
    nfrc_lookback_hours: int = 720,
    var_ratio_weight: float = 0.50,
    var_ratio_lookback_hours: int = 336,
    var_ratio_horizons: tuple[int, ...] = (4, 8),
    use_rank_normalization: bool = False,
    weight_ema_alpha: float = 0.025,
    rebalance_deadband_frac: float = 0.03,
    use_maker_alo: bool = True,
    idle_cash_lending_apr_pct: float | None = None,
    margin_buffer_share: float = 0.05,
    per_coin_stop_loss_bps: float = 1200.0,
    blacklisted_coins: tuple[str, ...] | None = None,
) -> xsec.XSecAlphaConfig:
    """Return the validated ``W4_NFRC30_VR14_Z`` configuration for ``xs_funding_vr_paper``."""
    eff_blacklist = (
        xsec.DEFAULT_XS_BLACKLISTED_COINS
        if blacklisted_coins is None
        else tuple(blacklisted_coins)
    )
    return xsec.XSecAlphaConfig(
        starting_capital_usd=starting_capital_usd,
        target_gross_leverage=target_gross_leverage,
        max_gross_leverage=2.0,
        per_leg_margin_leverage=per_leg_margin_leverage,
        min_oi_usd=min_oi_usd,
        min_day_vol_usd=min_day_vol_usd,
        max_impact_spread_bps=max_impact_spread_bps,
        min_active_coins=min_active_coins,
        max_single_coin_weight=max_single_coin_weight,
        max_coin_oi_share=0.01,
        rebalance_interval_hours=rebalance_interval_hours,
        signal_lookback_hours=24,
        beta_lookback_hours=168,
        vol_lookback_hours=72,
        rev_weight=0.0,
        funding_shock_weight=0.0,
        premium_disloc_weight=0.0,
        us_session_weight=0.0,
        vol_surge_weight=0.0,
        clv_pressure_weight=0.0,
        nfrc_weight=nfrc_weight,
        nfrc_horizon_hours=nfrc_horizon_hours,
        nfrc_lookback_hours=nfrc_lookback_hours,
        var_ratio_weight=var_ratio_weight,
        var_ratio_lookback_hours=var_ratio_lookback_hours,
        var_ratio_horizons=var_ratio_horizons,
        use_rank_normalization=use_rank_normalization,
        weight_ema_alpha=weight_ema_alpha,
        rebalance_deadband_frac=rebalance_deadband_frac,
        min_position_notional_usd=250.0,
        maker_fee_bps=1.5,
        taker_fee_bps=4.5,
        min_slippage_bps=1.5,
        use_maker_alo=use_maker_alo,
        btc_beta_neutralize=True,
        enable_dvol_spike_guard=False,
        min_tick_interval_ms=600_000,
        max_tick_nav_jump_pct=8.0,
        dd_half_leverage_pct=8.0,
        dd_halt_entries_pct=12.0,
        idle_cash_lending_apr_pct=idle_cash_lending_apr_pct,
        margin_buffer_share=margin_buffer_share,
        per_coin_stop_loss_bps=per_coin_stop_loss_bps,
        blacklisted_coins=eff_blacklist,
        strategy_id=STRATEGY_ID,
    )


def run_xs_funding_vr_paper_tick(
    client: httpx.Client | None = None,
    *,
    state_dir: Path,
    cfg: xsec.XSecAlphaConfig | None = None,
    now_ms: int | None = None,
    live_ctxs: dict[str, dict[str, Any]] | None = None,
    candles_by_coin: dict[str, list[dict[str, Any]]] | None = None,
    funding_by_coin: dict[str, list[dict[str, Any]]] | None = None,
    force_rebalance: bool = False,
    exit_only: bool = False,
    info_url: str = xsec.HL_INFO_URL,
) -> dict[str, Any]:
    """Run one idempotent Cross-Sectional Funding Decoupling + Variance-Ratio paper tick."""
    eff_cfg = cfg if cfg is not None else default_xs_funding_vr_config()
    if eff_cfg.strategy_id != STRATEGY_ID:
        eff_cfg = replace(eff_cfg, strategy_id=STRATEGY_ID)
    return xsec.run_xsec_alpha_paper_tick(
        client,
        state_dir=state_dir,
        cfg=eff_cfg,
        now_ms=now_ms,
        live_ctxs=live_ctxs,
        candles_by_coin=candles_by_coin,
        funding_by_coin=funding_by_coin,
        force_rebalance=force_rebalance,
        exit_only=exit_only,
        info_url=info_url,
    )
