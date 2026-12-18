"""Dynamic Promoted Neutral Alpha Pool Paper Sleeve (HyperCore LIQ30, 1h).

Executes the daily-replenished orthogonal neutral alpha registry from
``config/promoted_alphas/`` in isolated pickle-free sandboxes and routes the
netted composite signal through the battle-tested accounting, realized
``fundingHistory`` settlement, two-stage NAV sanity guard, liquidity caps,
BTC-beta neutralization, and Tier-0 idle reserve sweep engine in
:mod:`hl_quant.hl_xsec_alpha_paper`.

Isolated in Sandbox (0% Autopilot capital weight by default until promoted via
Readiness Score and Forward Judge gates) so headline Core KPIs remain clean.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx

from hl_quant import hl_xsec_alpha_paper as xsec

STRATEGY_ID = "promoted_alpha_pool_paper"


def default_promoted_alpha_pool_config(
    *,
    starting_capital_usd: float = 50_000.0,
    target_gross_leverage: float = 2.25,
    per_leg_margin_leverage: float = 4.0,
    min_oi_usd: float = 2_000_000.0,
    min_day_vol_usd: float = 2_000_000.0,
    max_impact_spread_bps: float = 15.0,
    min_active_coins: int = 8,
    max_single_coin_weight: float = 0.075,
    # Every 4h with twice the deadband: hourly rebalancing cost the pool $213 in its first 8 days
    # (about 19% a year of its capital) on 72% internally offsetting signals. The EMA only steps on a
    # rebalance, so 0.35 per hour becomes 1 - 0.65**4 per 4h: the same smoothing, fewer trades.
    rebalance_interval_hours: float = 4.0,
    weight_ema_alpha: float = 0.8215,
    rebalance_deadband_frac: float = 0.06,
    use_maker_alo: bool = True,
    idle_cash_lending_apr_pct: float | None = None,
    margin_buffer_share: float = 0.05,
    per_coin_stop_loss_bps: float = 1200.0,
    registry_dir: str | None = None,
    blacklisted_coins: tuple[str, ...] | None = None,
) -> xsec.XSecAlphaConfig:
    """Return the default configuration for ``promoted_alpha_pool_paper``."""
    eff_blacklist = (
        xsec.DEFAULT_XS_BLACKLISTED_COINS
        if blacklisted_coins is None
        else tuple(blacklisted_coins)
    )
    return xsec.XSecAlphaConfig(
        starting_capital_usd=starting_capital_usd,
        target_gross_leverage=target_gross_leverage,
        max_gross_leverage=2.75,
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
        nfrc_weight=0.0,
        var_ratio_weight=0.0,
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
        dd_half_leverage_pct=10.0,
        dd_halt_entries_pct=15.0,
        idle_cash_lending_apr_pct=idle_cash_lending_apr_pct,
        margin_buffer_share=margin_buffer_share,
        per_coin_stop_loss_bps=per_coin_stop_loss_bps,
        blacklisted_coins=eff_blacklist,
        use_rl_alpha_ensemble=False,
        use_promoted_alpha_pool=True,
        promoted_alpha_registry_dir=registry_dir,
        rl_ensemble_lookback_hours=672,
        strategy_id=STRATEGY_ID,
    )


def run_promoted_alpha_pool_paper_tick(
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
    """Run one idempotent Promoted Neutral Alpha Pool paper tick."""
    eff_cfg = cfg if cfg is not None else default_promoted_alpha_pool_config()
    if eff_cfg.strategy_id != STRATEGY_ID or not eff_cfg.use_promoted_alpha_pool:
        eff_cfg = replace(eff_cfg, strategy_id=STRATEGY_ID, use_promoted_alpha_pool=True)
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
