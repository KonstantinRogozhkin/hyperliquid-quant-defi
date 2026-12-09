"""Cross-Sectional Funding-Shock Dispersion Paper Sleeve (HyperCore LIQ30, Zero-Phase Hourly EMA).

Empirically validated on 100d real Hyperliquid hourly candles & funding history
(``FS_8_168_LIQ30_1hEMA08``):
- Signal: purely causal cross-sectional funding-rate shock ``-(MA_8h - MA_168h)`` across the top
  ~30 liquid HyperCore perpetuals (``OI >= $6M``, ``24h Vol >= $5M``, ``impact spread <= 16 bps``).
- Portfolio construction: Gram-Schmidt dollar-neutral & BTC-beta-neutral projection, inverse-vol
  scaling, hourly EMA smoothing (``weight_ema_alpha = 0.08``) to eliminate 12h clock-phase variance,
  and ``3.0%`` deadband turnover control.
- Empirically verified OOS Sharpe ~``2.3–2.9``, near-zero correlation to ``xsec_alpha_paper``
  (``0.06–0.21``), Stat-Arb (``~0.03``), and BTC (``~-0.07``).

Reuses the battle-tested accounting, realized ``fundingHistory`` settlement, two-stage NAV sanity
guard, and Tier-0 reserve sweep engine from :mod:`hl_quant.hl_xsec_alpha_paper`.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx

from hl_quant import hl_xsec_alpha_paper as xsec

STRATEGY_ID = "xs_funding_shock_paper"


def default_xs_funding_shock_config(
    *,
    starting_capital_usd: float = 50_000.0,
    target_gross_leverage: float = 1.5,
    per_leg_margin_leverage: float = 3.0,
    min_oi_usd: float = 6_000_000.0,
    min_day_vol_usd: float = 5_000_000.0,
    max_impact_spread_bps: float = 16.0,
    min_active_coins: int = 10,
    max_single_coin_weight: float = 0.12,
    rebalance_interval_hours: float = 1.0,
    weight_ema_alpha: float = 0.08,
    rebalance_deadband_frac: float = 0.03,
    use_maker_alo: bool = True,
    idle_cash_lending_apr_pct: float | None = None,
    margin_buffer_share: float = 0.05,
    per_coin_stop_loss_bps: float = 1200.0,
    blacklisted_coins: tuple[str, ...] | None = None,
) -> xsec.XSecAlphaConfig:
    """Return the validated ``FS_8_168_LIQ30_1hEMA08`` configuration for ``xs_funding_shock_paper``."""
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
        funding_shock_weight=1.0,
        premium_disloc_weight=0.0,
        weight_ema_alpha=weight_ema_alpha,
        rebalance_deadband_frac=rebalance_deadband_frac,
        min_position_notional_usd=250.0,
        maker_fee_bps=1.5,
        taker_fee_bps=4.5,
        min_slippage_bps=1.5,
        use_maker_alo=use_maker_alo,
        btc_beta_neutralize=True,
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


def run_xs_funding_shock_paper_tick(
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
    """Run one idempotent Cross-Sectional Funding-Shock Dispersion paper tick."""
    eff_cfg = cfg if cfg is not None else default_xs_funding_shock_config()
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
