from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

from hl_quant.alpha.carry.spot_perp.models import PORTFOLIO_MARGIN_LTV, SpotPerpPaperConfig
from hl_quant.common.num import as_float


def _is_liquid_pair(base_symbol: str, cfg: SpotPerpPaperConfig) -> bool:
    c = str(base_symbol or "").upper()
    return bool(c and c in {str(s).upper() for s in (cfg.liquid_pairs or ())})


def _effective_liq_guard(
    base_symbol: str,
    is_squeeze: bool,
    cfg: SpotPerpPaperConfig,
) -> tuple[float, float]:
    """Return ``(eff_max_perp_leverage, req_min_liq_distance_pct)`` consistently for entry & Step 3."""
    if cfg.use_tier_based_leverage and _is_liquid_pair(base_symbol, cfg):
        base_max_lev = max(float(cfg.max_perp_leverage), float(cfg.liquid_pair_max_perp_leverage))
        base_min_liq = float(cfg.liquid_pair_min_liq_distance_pct)
    else:
        base_max_lev = float(cfg.max_perp_leverage)
        base_min_liq = float(cfg.min_liq_distance_pct)
    if is_squeeze:
        return min(base_max_lev, 1.25), 50.0
    return base_max_lev, base_min_liq


def resolve_tier_perp_leverage(
    asset_tier: str,
    cfg: SpotPerpPaperConfig,
    *,
    max_leverage: int = 10,
    base_symbol: str = "",
) -> float:
    """Resolve perp leverage by liquid-pair override or asset tier, capped by market max_leverage."""
    cap = max(1.0, float(max_leverage or 10))
    if not cfg.use_tier_based_leverage:
        return min(cap, max(1.0, float(cfg.target_perp_leverage)))
    if base_symbol and _is_liquid_pair(base_symbol, cfg):
        raw = float(cfg.liquid_pair_perp_leverage)
        return min(cap, min(4.0, max(1.0, raw)))
    t = str(asset_tier or "")
    if t == "Gold RWA":
        raw = cfg.gold_rwa_perp_leverage
    elif t == "Crypto - Large Cap":
        raw = cfg.large_cap_perp_leverage
    elif t == "Crypto - Mid Cap":
        raw = cfg.mid_cap_perp_leverage
    else:
        raw = cfg.small_meme_perp_leverage
    return min(cap, max(1.0, float(raw)))


def _resolve_spot_collateral_apr_pct(
    base_symbol: str,
    spot_token: str,
    ys_inputs: dict[str, Any],
    cfg: SpotPerpPaperConfig,
    *,
    direction: str = "forward",
) -> float:
    """Resolve yield-bearing spot collateral APR (%) across scan, entry, accrual, and exit."""
    if not cfg.enable_yield_bearing_collateral or direction == "reverse":
        return 0.0
    b = str(base_symbol or "").upper()
    tok = str(spot_token or "").upper()
    if tok in ("KHYPE", "STHYPE"):
        kh = as_float(ys_inputs.get("khype_apy_pct"))
        sh = as_float(ys_inputs.get("sthype_apy_pct"))
        live = (kh, sh) if tok == "KHYPE" else (sh, kh)
        return next((v for v in live if v > 0.0), float(cfg.default_lst_collateral_apr_pct))
    if b == "HYPE":
        return 0.0  # plain HYPE on HyperCore is not staked
    if b == "FEUSD" or tok == "FEUSD":
        return max(as_float(ys_inputs.get("morpho_feusd_apy_pct")), float(cfg.default_lst_collateral_apr_pct))
    if tok in ("UETH", "ETH") or b == "ETH":
        return max(
            as_float(ys_inputs.get("ueth_apy_pct")),
            as_float(ys_inputs.get("eth_staking_apy_pct")),
            float(cfg.default_ueth_collateral_apr_pct),
        )
    if tok in ("UBTC", "BTC") or b == "BTC":
        return max(
            as_float(ys_inputs.get("ubtc_apy_pct")),
            as_float(ys_inputs.get("btc_yield_apy_pct")),
            float(cfg.default_ubtc_collateral_apr_pct),
        )
    return 0.0


def loop_collateral_token(spot_token: str, *, khype_loop: bool) -> str:
    """The token that backs the pair: the kHYPE loop mints its plain HYPE leg into kHYPE."""
    return "KHYPE" if khype_loop and str(spot_token or "").upper() == "HYPE" else spot_token


def portfolio_margin_haircut(spot_token: str | None, cfg: SpotPerpPaperConfig) -> float | None:
    """Share of the spot leg that is no margin for the short; ``None`` when HyperCore does not take the token at all."""
    ltv = PORTFOLIO_MARGIN_LTV.get(str(spot_token or "").upper())
    if ltv is None:
        return None
    return min(0.95, max(1.0 - ltv, float(cfg.portfolio_margin_collateral_haircut)))


def compute_spot_perp_locked_roe_hurdle_apr(
    *,
    tier0_apr_pct: float,
    hlp_apr_pct: float,
    rt_cost_bps: float,
    capital_lock_multiplier: float,
    amort_days: float = 7.0,
    buffer_apr_pct: float = 2.0,
    net_collateral_yield_apr_pct: float = 0.0,
) -> tuple[float, float]:
    """Compute exact Locked Capital ROE entry hurdle for Spot+Perp carry.

    Formula:
        required_locked_roe = max(Tier0, HLP) + (RT_Cost_pct * 365 / amort_days) + buffer_apr_pct
        required_nominal_funding_ewma_24h = required_locked_roe * capital_lock_multiplier - net_collateral_yield_apr

    Returns ``(required_locked_roe_apr_pct, required_nominal_funding_apr_pct)``.
    """
    reserve_apr = max(0.0, as_float(tier0_apr_pct, 0.0), as_float(hlp_apr_pct, 0.0))
    rt_cost_pct = max(0.0, as_float(rt_cost_bps, 0.0)) / 100.0
    amort_drag_apr = rt_cost_pct * (365.0 / max(1.0, as_float(amort_days, 7.0)))
    req_locked_roe = reserve_apr + amort_drag_apr + max(0.0, as_float(buffer_apr_pct, 0.0))
    mult = max(1.0, as_float(capital_lock_multiplier, 1.0))
    req_nominal = req_locked_roe * mult - as_float(net_collateral_yield_apr_pct, 0.0)
    return round(req_locked_roe, 4), round(req_nominal, 4)


def compute_spot_perp_exit_roe_hurdle_apr(
    *,
    exit_benchmark_apr_pct: float,
    exit_cost_usd: float,
    net_equity_usd: float,
    exit_amort_days: float = 14.0,
    entry_roe_hurdle_apr_pct: float | None = None,
    min_hysteresis_gap_apr_pct: float = 0.01,
) -> float:
    """Compute sunk-cost-aware passive ROE exit hurdle: ``exit_benchmark - exit_fee_amortization``.

    Strictly guarantees ``exit_roe_hurdle < entry_roe_hurdle`` when ``entry_roe_hurdle_apr_pct``
    is provided (hysteresis invariant).
    """
    bench = max(0.0, as_float(exit_benchmark_apr_pct, 0.0))
    eq = max(1.0, as_float(net_equity_usd, 1.0))
    cost = max(0.0, as_float(exit_cost_usd, 0.0))
    amort_d = max(1.0, as_float(exit_amort_days, 14.0))
    exit_fee_amort_apr = (cost / eq) * 100.0 * (365.0 / amort_d)
    exit_hurdle = bench - exit_fee_amort_apr
    if entry_roe_hurdle_apr_pct is not None:
        max_allowed = float(entry_roe_hurdle_apr_pct) - max(1e-4, as_float(min_hysteresis_gap_apr_pct, 0.01))
        if exit_hurdle >= max_allowed:
            exit_hurdle = max_allowed
    return round(exit_hurdle, 4)


def _is_khype_loop_eligible(
    base_symbol: str,
    spot_token: str,
    cfg: SpotPerpPaperConfig,
    *,
    direction: str = "forward",
    use_portfolio_margin: bool = False,
    only_isolated: bool = False,
    is_proxy_hedge: bool = False,
) -> bool:
    if (
        not cfg.enable_khype_collateral_loop
        or not cfg.enable_yield_bearing_collateral
        or direction == "reverse"
        or use_portfolio_margin
        or only_isolated
        or is_proxy_hedge
    ):
        return False
    allowed = {str(x).upper() for x in cfg.khype_loop_assets}
    return str(base_symbol or "").upper() in allowed or str(spot_token or "").upper() in allowed


def _compute_khype_loop_sizing(
    perp_leverage: float,
    *,
    max_ltv: float = 0.60,
    own_margin_floor: float = 0.10,
) -> tuple[float, float, float]:
    """Compute ``(own_perp_margin_ratio, borrowed_margin_ratio, capital_lock_multiplier)`` for kHYPE/HyperLend loop.

    With ``perp_leverage=2.3`` (full perp margin ``0.4348``), ``max_ltv=0.60``, and ``own_margin_floor=0.10``:
    - ``borrowed_margin_ratio = min(0.60, max(0.0, 0.4348 - 0.10)) = 0.3348`` (safe LTV 33.5%)
    - ``own_perp_margin_ratio = 0.4348 - 0.3348 = 0.10``
    - ``capital_lock_multiplier = 1.0 + 0.10 = 1.10x`` (down from ``1.4348x``!)
    """
    lev = max(1.0, as_float(perp_leverage, 2.0))
    full_perp_ratio = 1.0 / lev
    safe_ltv = min(0.65, max(0.0, as_float(max_ltv, 0.60)))
    floor_m = min(full_perp_ratio, max(0.05, as_float(own_margin_floor, 0.10)))
    borrowed_ratio = min(safe_ltv, max(0.0, full_perp_ratio - floor_m))
    own_perp_ratio = max(0.0, full_perp_ratio - borrowed_ratio)
    cap_lock_mult = 1.0 + own_perp_ratio
    return round(own_perp_ratio, 6), round(borrowed_ratio, 6), round(cap_lock_mult, 6)


def check_lst_loop_safety(
    *,
    borrow_apr_pct: float,
    spot_volume_24h_usd: float,
    hyperevm_native_mint_available: bool = False,
    max_borrow_apr_pct: float = 7.5,
    min_spot_volume_24h_usd: float = 50_000.0,
) -> tuple[bool, str]:
    """Fail-closed liquidity and borrow-rate guard for ``kHYPE``/``stHYPE`` collateral loops.

    Prevents routing into thin HyperCore LST spot books (e.g. ``@336`` KHYPE/USDC or
    ``@297`` STHYPE/USDH) without native HyperEVM mint/stake access, and enforces the
    empirical borrow-rate breakeven cap versus unlooped LST carry.
    """
    borrow = as_float(borrow_apr_pct, float("inf"))
    if not math.isfinite(borrow) or borrow > float(max_borrow_apr_pct):
        return False, "borrow_apr_above_breakeven"
    if not hyperevm_native_mint_available:
        vol = max(0.0, as_float(spot_volume_24h_usd, 0.0))
        if vol < float(min_spot_volume_24h_usd):
            return False, "thin_hypercore_lst_book_requires_hyperevm_mint"
    return True, "ok"


def _PerpMMR(max_leverage: object) -> float:
    """Hyperliquid maintenance margin fraction: ``1 / (2 * max_leverage)`` (e.g. 40x -> 1.25%, 3x -> 16.67%)."""
    try:
        lev = float(max_leverage)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        lev = 10.0
    if not math.isfinite(lev) or lev < 1.0:
        lev = 10.0
    return 0.5 / lev


def is_good_settlement_entry_window(
    now_utc: datetime | int | float,
    *,
    ewma_confirmed: bool | None = None,
    pre_settlement_block_minutes: int = 45,
) -> bool:
    """Block ``:00..:10`` globally and block ``< pre_settlement_block_minutes`` before ``:00`` without EWMA confirmation.

    ``now_utc`` is the tick time (datetime, epoch seconds or epoch ms); it is required so replays never
    depend on the wall clock.
    """
    if now_utc is None:
        raise TypeError("is_good_settlement_entry_window requires now_utc (the tick time)")
    if isinstance(now_utc, bool):
        return False
    elif isinstance(now_utc, (int, float)):
        val = float(now_utc)
        if not math.isfinite(val):
            return False
        if val > 1e12:
            val /= 1000.0
        try:
            dt = datetime.fromtimestamp(val, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return False
    else:
        dt = now_utc.astimezone(timezone.utc) if now_utc.tzinfo else now_utc.replace(tzinfo=timezone.utc)
    if dt.minute <= 10:
        return False
    if ewma_confirmed is None:
        return True
    mins_to_settlement = 60 - dt.minute
    if mins_to_settlement < max(0, int(pre_settlement_block_minutes)):
        return bool(ewma_confirmed)
    return True


def _pos_spot_equity(p_row: dict[str, Any]) -> float:
    return as_float(p_row.get("spot_collateral_usd"), as_float(p_row.get("spot_notional_usd"), 0.0))


def _pos_net_equity(p_row: dict[str, Any], *, include_boros: bool = True) -> float:
    bm = as_float(p_row.get("boros_margin_usd"), 0.0) if include_boros else 0.0
    return (
        _pos_spot_equity(p_row)
        + as_float(p_row.get("perp_margin_usd"), 0.0)
        - as_float(p_row.get("khype_borrowed_margin_usd"), 0.0)
        + bm
    )
