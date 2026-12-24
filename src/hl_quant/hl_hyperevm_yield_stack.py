"""HyperEVM Composable Delta-Neutral Yield Stack Monitor & Risk Calculator.

100% read-only calculator combining:
1. **DeFiLlama Live HyperEVM Pools** (`kinetiq-khype`, `sthype`, `hyperlend-pooled`, `felix-cdp`,
   `morpho-blue FEUSDCV2`, `project-x WHYPE-USDC`, `liminal-basis`, `hyperliquid-hlp`);
2. **Live HyperCore `HYPE` Perp Funding** (`metaAndAssetCtxs`);
3. **Live Pendle Boros `Hyperliquid HYPE` Fixed-Rate Maturity Bid** (`hl_boros_fixed_funding.py`).

Models realistic capital allocation (spot/LST leg + perp margin collateral buffer), liquidation
move distance on the short perp leg, optional looping LTV/borrow drag, and benchmarks every
delta-neutral stack directly against passive **HLP** (`~$152.5M` TVL).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import html
import math
import time
from typing import Any

import httpx
from hl_quant.common.http import make_client

from hl_quant import hl_boros_fixed_funding as boros, hl_hyperevm_defi as evm
from hl_quant.common.degradation import note_degraded, warn_degraded
from hl_quant.data.defillama import DEFILLAMA_LEND_BORROW_URL, DEFILLAMA_POOLS_URL, get_defillama
from hl_quant.portfolio.pt_loop import build_limusd_loop_row_kwargs, build_pendle_pt_loop_row_kwargs

PENDLE_V2_MARKETS_ALL_URL = "https://api-v2.pendle.finance/core/v1/markets/all"
ETHENA_YIELD_API_URL = "https://ethena.fi/api/yields/protocol-and-staking-yield"
# Hard-excluded protocols & assets (exploits, withdrawal freezes, concentrated/KYC/DAT equity traps)
EXCLUDED_PROTOCOLS: frozenset[str] = frozenset(
    {
        "resolv",
        "resolv-usr",
        "resolv-rlp",
        "3jane-lending",
        "3jane",
        "apyx-protocol",
        "apyx",
        "forest-road",
        "growihf",
        "d2-finance",
    }
)
EXCLUDED_ASSETS: frozenset[str] = frozenset(
    {"STUSDS", "SUSDFR", "USD3", "SUSD3", "APYUSD", "APXUSD", "USR", "RLP"}
)
HYPERLEND_MAX_SAFE_UTILIZATION_PCT = 88.0
BORROW_POOL_MAX_UTILIZATION_PCT = 90.0
MIN_CROSS_CHAIN_VAULT_TVL_USD = 5_000_000.0
MIN_PENDLE_PT_LIQUIDITY_USD = 2_000_000.0
MIN_HYPEREVM_PENDLE_PT_LIQUIDITY_USD = 500_000.0
MIN_PENDLE_PT_TTM_DAYS = 14.0
MAX_PENDLE_PT_TTM_DAYS = 180.0
# Implied yields a new PT lot may be bought at; outside the range the quote is a depeg or a broken pool.
MIN_PENDLE_PT_IMPLIED_PCT = 0.5
MAX_PENDLE_PT_IMPLIED_PCT = 45.0
_CHAIN_ID_NAMES: dict[int, str] = {
    1: "Ethereum",
    42161: "Arbitrum",
    8453: "Base",
    999: "HyperEVM",
    143: "Monad",
}
_PENDLE_PT_ALLOWLIST: tuple[tuple[str, str, float, bool], ...] = (
    # (symbol_substring_upper, issuer_group, bridge_roll_drag_pct, is_hype_lst)
    ("SUSDAI", "usdai", 0.50, False),
    ("STRUSD", "tori", 0.40, False),
    ("SUSDX", "axis", 0.40, False),
    ("SIUSD", "infinifi", 0.40, False),
    ("SUSDE", "ethena", 0.40, False),
    ("KHYPE", "kinetiq", 0.40, True),
)


@dataclass(frozen=True, slots=True)
class HyperEvmYieldInputs:
    observed_at_ms: int
    hype_mark_px: float
    hype_funding_apr_pct: float
    boros_hype_market_name: str
    boros_hype_fixed_bid_apr_pct: float | None
    boros_hype_days_to_maturity: float
    khype_apy_pct: float
    khype_tvl_usd: float
    sthype_apy_pct: float
    sthype_tvl_usd: float
    morpho_feusd_apy_pct: float
    morpho_feusd_tvl_usd: float
    hyperlend_khype_tvl_usd: float
    felix_whype_tvl_usd: float
    liminal_xhype_apy_pct: float
    hlp_apr_pct: float
    hlp_tvl_usd: float
    hyperlend_usdc_apy_pct: float = 0.0
    hyperlend_usdc_tvl_usd: float = 0.0
    felix_usdc_apy_pct: float = 0.0
    felix_usdc_tvl_usd: float = 0.0
    # Wave-2 honest lendBorrow + expanded HyperEVM venues
    khype_borrow_apr_pct: float = 0.0
    khype_borrow_pool_unavailable: bool = False
    limusd_borrow_apr_pct: float = 0.0
    limusd_borrow_pool_unavailable: bool = False
    hyperlend_usdc_utilization_pct: float | None = 0.0  # None: not quoted, so the pool is gated
    hyperlend_usdc_utilization_gated: bool = False
    felix_feusd_stability_apy_pct: float = 0.0
    felix_feusd_stability_tvl_usd: float = 0.0
    hyperliquid_earn_usdc_apy_pct: float = 0.0
    hyperliquid_earn_usdc_tvl_usd: float = 0.0
    liminal_limusd_apy_pct: float = 0.0
    liminal_limusd_tvl_usd: float = 0.0
    valantis_sthype_apy_pct: float = 0.0
    valantis_sthype_tvl_usd: float = 0.0
    hyperbeat_usdc_apy_pct: float = 0.0
    hyperbeat_usdc_tvl_usd: float = 0.0
    morpho_feusdt0_apy_pct: float = 0.0
    morpho_feusdt0_tvl_usd: float = 0.0
    # Wave-4 smoothed HYPE funding + cross-chain vetted Tier-0/Yield-Stack & Pendle v2 PT inputs
    # hype_funding_7d_apr_pct is retained as diagnostic telemetry alongside the 30d basis anchor.
    hype_funding_7d_apr_pct: float = 0.0
    hype_funding_30d_apr_pct: float = 0.0
    # 0.0 is ambiguous (valid zero/negative history vs. no fetch), so availability is tracked explicitly.
    hype_funding_30d_available: bool = False
    susde_live_apr_pct: float = 0.0
    arb_morpho_gtusdgp_apy_pct: float = 0.0
    arb_morpho_gtusdgp_tvl_usd: float = 0.0
    eth_fluid_lite_usdc_apy_pct: float = 0.0
    eth_fluid_lite_usdc_tvl_usd: float = 0.0
    axis_susdx_apy_pct: float = 0.0
    axis_susdx_tvl_usd: float = 0.0
    tori_strusd_apy_pct: float = 0.0
    tori_strusd_tvl_usd: float = 0.0
    midas_mhyper_apy_pct: float = 0.0
    midas_mhyper_tvl_usd: float = 0.0
    pendle_feed_ok: bool = False
    pendle_pt_markets: tuple[dict[str, Any], ...] = ()
    # Every live series of the allowlisted stable PTs, entry filters aside: prices lots already held.
    pendle_pt_marks: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class YieldStackStrategyRow:
    name: str
    rate_type: str  # "Fixed (Boros)" | "Fixed (Pendle PT)" | "Floating" | "Benchmark" | "Blocked (Neg-Carry)"
    gross_stacked_apr_pct: float  # on hedged notional
    capital_efficiency_pct: float  # % of total deposit deployed as hedged notional (e.g. 66.7% at 2x perp margin)
    net_deposit_apr_pct: float  # true net APR on total $ deposit after margin split & borrow cost
    spread_vs_hlp_pct: float
    perp_leverage: float
    liq_buffer_pct: float  # approximate % upward HYPE rally before short perp margin hits liquidation
    key_risks: str
    allocatable: bool = True
    issuer_group: str = ""
    chain: str = "HyperEVM"
    liquidity_usd: float = 0.0
    borrow_apr_pct: float = 0.0  # loan rate behind a PT loop

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_allocatable_yield_stack_strategy(row: dict[str, Any] | YieldStackStrategyRow) -> bool:
    """Return True only when a Yield Stack row is eligible for capital allocation (excludes Benchmarks and Blocked loops)."""
    if isinstance(row, YieldStackStrategyRow):
        if not row.allocatable:
            return False
        rt = str(row.rate_type or "").strip().lower()
        return rt != "benchmark" and not rt.startswith("blocked")
    if not isinstance(row, dict):
        return False
    if row.get("allocatable") is False or bool(row.get("is_benchmark")) or bool(row.get("negative_carry_loop")):
        return False
    rt = str(row.get("rate_type") or "").strip().lower()
    return rt != "benchmark" and not rt.startswith("blocked")


def is_tier0_lending_pool_eligible(inputs: dict[str, Any] | None, apy_key: str) -> bool:
    """Return False when a lending pool is utilization-gated (e.g. HyperLend USDC > 88% utilization or unknown)."""
    if not isinstance(inputs, dict):
        return True
    if apy_key == "hyperlend_usdc_apy_pct":
        if bool(inputs.get("hyperlend_usdc_utilization_gated")):
            return False
        util_raw = inputs.get("hyperlend_usdc_utilization_pct", 0.0)
        if util_raw is None or _f(util_raw, 0.0) > HYPERLEND_MAX_SAFE_UTILIZATION_PCT:
            return False
    return True


@dataclass(frozen=True, slots=True)
class HyperEvmYieldSnapshot:
    inputs: HyperEvmYieldInputs
    strategies: list[YieldStackStrategyRow]

    def to_dict(self) -> dict[str, Any]:
        return {"inputs": self.inputs.to_dict(), "strategies": [s.to_dict() for s in self.strategies]}


def _f(v: object, default: float = 0.0) -> float:
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _perp_liq_buffer_pct(lev: float, mmr: float = 0.05) -> float:
    """Exact short-perp upward move (%) before maintenance margin ``mmr`` is breached: ``(1/L - mmr) / (1 + mmr)``."""
    eff_lev = max(1.0, float(lev))
    eff_mmr = max(0.0, float(mmr))
    return round(max(0.0, (1.0 / eff_lev - eff_mmr) / (1.0 + eff_mmr) * 100.0), 1)


def build_hyperevm_yield_strategies(
    inp: HyperEvmYieldInputs,
    *,
    perp_leverage: float = 2.0,
    loop_ltv: float = 0.50,
    assumed_stable_borrow_apr_pct: float = 3.5,
    stable_market_utilization: float = 0.80,
    boros_margin_share: float = 0.10,
    boros_fee_drag_bps: float = 10.0,
    perp_mmr: float = 0.05,
    valantis_min_cooldown_adj_edge_pct: float = 2.0,
) -> list[YieldStackStrategyRow]:
    """Compute realistic capital-adjusted net APRs and liquidation buffers for 5 HyperEVM stacks.

    Borrow cost for the loop is never below what the live stable market implies: lenders earn
    ``supply = borrow * utilization`` (before reserve fees), so ``borrow >= supply / utilization``.
    Boros fixed-rate stacks account for separate Boros margin collateral and amortized fee drag, and
    never overwrite a superior or positive floating perp funding rate with an inferior/negative Boros rate.
    """
    # Split-capital delta-neutral: 1 unit spot LST + (1 / perp_leverage) unit USDC perp margin
    # -> hedged notional as share of total deposit = 1 / (1 + 1/L) = L / (L + 1)
    lev = max(1.0, float(perp_leverage))
    cap_eff = lev / (lev + 1.0)
    liq_buf_pct = _perp_liq_buffer_pct(lev, perp_mmr)
    # Wave-4: when 30d-smoothed HYPE funding is available (including zero or negative regimes),
    # apply the conservative minimum so brief 1h funding spikes cannot inflate LST-Perp carry.
    has_hype_30d_hist = bool(inp.hype_funding_30d_available) or (inp.hype_funding_30d_apr_pct != 0.0)
    eff_hype_funding_apr = (
        (min(inp.hype_funding_apr_pct, inp.hype_funding_30d_apr_pct) - 0.40)
        if has_hype_30d_hist
        else inp.hype_funding_apr_pct
    )

    has_boros = (
        inp.boros_hype_fixed_bid_apr_pct is not None
        and inp.boros_hype_fixed_bid_apr_pct > 0.0
        and inp.boros_hype_days_to_maturity >= 7.0
    )
    boros_fee_apr = (
        (max(0.0, float(boros_fee_drag_bps)) / 100.0) * (365.0 / max(float(inp.boros_hype_days_to_maturity), 7.0))
        if has_boros
        else 0.0
    )
    net_boros_leg_apr = (float(inp.boros_hype_fixed_bid_apr_pct) - boros_fee_apr) if has_boros and inp.boros_hype_fixed_bid_apr_pct is not None else None
    boros_cap_eff = 1.0 / (1.0 + 1.0 / lev + max(0.0, float(boros_margin_share)))

    rows: list[YieldStackStrategyRow] = []

    # 1. Fixed-Rate Locked Delta-Neutral: kHYPE + Short HYPE Perp + Short Boros HYPE Fixed
    if net_boros_leg_apr is not None and net_boros_leg_apr > 0.0:
        gross_fix = inp.khype_apy_pct + net_boros_leg_apr
        net_fix = gross_fix * boros_cap_eff
        rows.append(
            YieldStackStrategyRow(
                name=f"kHYPE + Short HYPE + Boros Fix ({inp.boros_hype_days_to_maturity:.0f}d)",
                rate_type="Fixed (Boros)",
                gross_stacked_apr_pct=round(gross_fix, 2),
                capital_efficiency_pct=round(boros_cap_eff * 100.0, 1),
                net_deposit_apr_pct=round(net_fix, 2),
                spread_vs_hlp_pct=round(net_fix - inp.hlp_apr_pct, 2),
                perp_leverage=lev,
                liq_buffer_pct=liq_buf_pct,
                key_risks="kHYPE депег, контракт Boros/Kinetiq, раздельная маржа Boros + перпа при ралли HYPE",
                issuer_group="kinetiq",
                liquidity_usd=round(inp.khype_tvl_usd, 2),
            )
        )

    # 2. Floating Delta-Neutral: kHYPE + Short HYPE Perp
    gross_flt = inp.khype_apy_pct + eff_hype_funding_apr
    net_flt = gross_flt * cap_eff
    rows.append(
        YieldStackStrategyRow(
            name="kHYPE + Short HYPE Perp (Floating)",
            rate_type="Floating",
            gross_stacked_apr_pct=round(gross_flt, 2),
            capital_efficiency_pct=round(cap_eff * 100.0, 1),
            net_deposit_apr_pct=round(net_flt, 2),
            spread_vs_hlp_pct=round(net_flt - inp.hlp_apr_pct, 2),
            perp_leverage=lev,
            liq_buffer_pct=liq_buf_pct,
            key_risks="Падение/отрицательный фандинг HYPE, kHYPE депег",
            issuer_group="kinetiq",
            liquidity_usd=round(inp.khype_tvl_usd, 2),
        )
    )

    # 3. Composable Loop: kHYPE collateral on HyperLend/Felix (LTV 50%) -> borrow feUSD/USDC -> perp margin
    # Only lock Boros on the loop if net Boros carry (after Boros margin & fee drag) strictly beats floating!
    util = min(max(float(stable_market_utilization), 0.05), 1.0)
    implied_borrow_apr = (inp.morpho_feusd_apy_pct / util) if inp.morpho_feusd_apy_pct > 0 else 0.0
    live_borrow_apr = max(0.0, float(inp.khype_borrow_apr_pct))
    borrow_apr = max(float(assumed_stable_borrow_apr_pct), implied_borrow_apr, live_borrow_apr)
    borrow_drag = loop_ltv * borrow_apr
    loop_boros_eff = 1.0 / (1.0 + max(0.0, float(boros_margin_share)))
    loop_flt_net = inp.khype_apy_pct + eff_hype_funding_apr - borrow_drag
    loop_fix_net = (
        (inp.khype_apy_pct + net_boros_leg_apr - borrow_drag) * loop_boros_eff
        if (net_boros_leg_apr is not None and net_boros_leg_apr > 0.0)
        else -math.inf
    )
    use_boros_loop = loop_fix_net > loop_flt_net
    gross_loop = inp.khype_apy_pct + (
        float(net_boros_leg_apr) if use_boros_loop and net_boros_leg_apr is not None else eff_hype_funding_apr
    )
    net_loop = loop_fix_net if use_boros_loop else loop_flt_net
    loop_cap_eff = round(loop_boros_eff * 100.0, 1) if use_boros_loop else 100.0
    loop_lev = round(1.0 / max(loop_ltv, 0.1), 1)
    loop_liq_buf = round(
        max(0.0, min(_perp_liq_buffer_pct(loop_lev, perp_mmr), (1.0 - loop_ltv / 0.78) * 100.0)), 1
    )
    negative_carry_loop = bool(
        (live_borrow_apr > 0.0 and live_borrow_apr >= (inp.khype_apy_pct + eff_hype_funding_apr))
        or (borrow_apr > 0.0 and net_loop <= 0.0)
    )
    borrow_pool_unavailable = bool(inp.khype_borrow_pool_unavailable)
    loop_blocked = bool(negative_carry_loop or borrow_pool_unavailable)
    if negative_carry_loop:
        loop_rate_type = "Blocked (Neg-Carry)"
        loop_risks = f"NEGATIVE-CARRY LOOP BLOCKED (live borrow {live_borrow_apr:.2f}% >= gross carry); не лупить!"
    elif borrow_pool_unavailable:
        loop_rate_type = "Blocked (Borrow Unavailable)"
        loop_risks = (
            f"BORROW POOL UNAVAILABLE (нет пула с подтверждённой utilization <= "
            f"{BORROW_POOL_MAX_UTILIZATION_PCT:.0f}% и TVL, live borrow {live_borrow_apr:.2f}%); не лупить!"
        )
    else:
        loop_rate_type = "Fixed (Boros)" if use_boros_loop else "Floating"
        loop_risks = "Двусторонний риск ликвидации (обвал HYPE на CDP + ралли HYPE на перпе), рост borrow rate"
    rows.append(
        YieldStackStrategyRow(
            name=f"Composable Loop: kHYPE -> Felix/HyperLend ({int(loop_ltv*100)}% LTV) -> Short HYPE",
            rate_type=loop_rate_type,
            gross_stacked_apr_pct=round(gross_loop, 2),
            capital_efficiency_pct=loop_cap_eff,
            net_deposit_apr_pct=round(net_loop, 2),
            spread_vs_hlp_pct=round(net_loop - inp.hlp_apr_pct, 2),
            perp_leverage=loop_lev,
            liq_buffer_pct=loop_liq_buf,
            key_risks=loop_risks,
            allocatable=not loop_blocked,
            issuer_group="kinetiq",
            liquidity_usd=round(inp.khype_tvl_usd, 2),
        )
    )

    # 4. Alternative LST: stHYPE + Short HYPE (+ Boros Fixed ONLY when net Boros beats floating)
    st_flt_net = (inp.sthype_apy_pct + eff_hype_funding_apr) * cap_eff
    st_fix_net = (
        (inp.sthype_apy_pct + net_boros_leg_apr) * boros_cap_eff
        if (net_boros_leg_apr is not None and net_boros_leg_apr > 0.0)
        else -math.inf
    )
    use_boros_st = st_fix_net > st_flt_net
    gross_st = inp.sthype_apy_pct + (
        float(net_boros_leg_apr) if use_boros_st and net_boros_leg_apr is not None else eff_hype_funding_apr
    )
    net_st = st_fix_net if use_boros_st else st_flt_net
    st_cap_eff = boros_cap_eff if use_boros_st else cap_eff
    rows.append(
        YieldStackStrategyRow(
            name="stHYPE + Short HYPE Perp" + (" + Boros Fix" if use_boros_st else ""),
            rate_type="Fixed (Boros)" if use_boros_st else "Floating",
            gross_stacked_apr_pct=round(gross_st, 2),
            capital_efficiency_pct=round(st_cap_eff * 100.0, 1),
            net_deposit_apr_pct=round(net_st, 2),
            spread_vs_hlp_pct=round(net_st - inp.hlp_apr_pct, 2),
            perp_leverage=lev,
            liq_buffer_pct=liq_buf_pct,
            key_risks="stHYPE ликвидность/депег, доливка маржи при ралли HYPE",
            issuer_group="sthype",
            liquidity_usd=round(inp.sthype_tvl_usd, 2),
        )
    )

    # 4b. Valantis stHYPE Restaking + Short HYPE (when live APY available)
    if inp.valantis_sthype_apy_pct > 0.0:
        val_gross = inp.valantis_sthype_apy_pct + eff_hype_funding_apr
        val_net = val_gross * cap_eff
        # 14-day unstake cooldown creates funding-flip trap risk: gate allocation unless net APR
        # clears unlevered LIMUSD by >= valantis_min_cooldown_adj_edge_pct (default +2.0%).
        val_cooldown_gated = (
            inp.liminal_limusd_apy_pct > 0.0
            and val_net < (inp.liminal_limusd_apy_pct + max(0.0, float(valantis_min_cooldown_adj_edge_pct)))
        )
        rows.append(
            YieldStackStrategyRow(
                name="Valantis stHYPE Restaking + Short HYPE Perp",
                rate_type="Cooldown-Gated (14d)" if val_cooldown_gated else "Floating",
                gross_stacked_apr_pct=round(val_gross, 2),
                capital_efficiency_pct=round(cap_eff * 100.0, 1),
                net_deposit_apr_pct=round(val_net, 2),
                spread_vs_hlp_pct=round(val_net - inp.hlp_apr_pct, 2),
                perp_leverage=lev,
                liq_buffer_pct=liq_buf_pct,
                key_risks=(
                    f"14d cooldown funding-flip risk gated (< LIMUSD {inp.liminal_limusd_apy_pct:.2f}% + {valantis_min_cooldown_adj_edge_pct:.1f}% edge)"
                    if val_cooldown_gated
                    else "Смарт-контракт Valantis/stHYPE, плавающий фандинг HYPE (без лупинга)"
                ),
                allocatable=not val_cooldown_gated,
                issuer_group="valantis",
                liquidity_usd=round(inp.valantis_sthype_tvl_usd, 2),
            )
        )

    # 4c. Unlevered Liminal Basis LIMUSD (explicitly NO looping when borrow > supply)
    if inp.liminal_limusd_apy_pct > 0.0:
        lim_loop_blocked = inp.limusd_borrow_apr_pct > inp.liminal_limusd_apy_pct
        rows.append(
            YieldStackStrategyRow(
                name="Liminal Basis (LIMUSD, Unlevered)",
                rate_type="Floating",
                gross_stacked_apr_pct=round(inp.liminal_limusd_apy_pct, 2),
                capital_efficiency_pct=100.0,
                net_deposit_apr_pct=round(inp.liminal_limusd_apy_pct, 2),
                spread_vs_hlp_pct=round(inp.liminal_limusd_apy_pct - inp.hlp_apr_pct, 2),
                perp_leverage=1.0,
                liq_buffer_pct=100.0,
                key_risks=(
                    f"Смарт-контракт Liminal; БЕЗ лупинга (live Morpho borrow {inp.limusd_borrow_apr_pct:.2f}% > supply)"
                    if lim_loop_blocked
                    else "Смарт-контракт Liminal, базис-доходность без кредитного плеча"
                ),
                issuer_group="liminal",
                liquidity_usd=round(inp.liminal_limusd_tvl_usd, 2),
            )
        )
        llk = build_limusd_loop_row_kwargs(liminal_limusd_apy_pct=inp.liminal_limusd_apy_pct, limusd_borrow_apr_pct=inp.limusd_borrow_apr_pct, hlp_apr_pct=inp.hlp_apr_pct, liquidity_usd=inp.liminal_limusd_tvl_usd, borrow_pool_unavailable=inp.limusd_borrow_pool_unavailable)
        if llk is not None:
            rows.append(YieldStackStrategyRow(**llk))

    # 4d. Wave-4 Vetted Cross-Chain Audited Delta-Neutral Stable Vaults (deducting 0.40% cross-chain friction)
    for v_name, v_group, v_chain, v_apy, v_tvl, v_risk in (
        (
            "Axis sUSDx (Cross-Venue Delta-Neutral)",
            "axis",
            "Ethereum",
            inp.axis_susdx_apy_pct,
            inp.axis_susdx_tvl_usd,
            "Аудит OZ/Zellic; кросс-биржевой базис-кэри, риск смарт-контракта/моста (-0.40% фрикция)",
        ),
        (
            "Tori Finance strUSD (Delta-Neutral Basis)",
            "tori",
            "Ethereum",
            inp.tori_strusd_apy_pct,
            inp.tori_strusd_tvl_usd,
            "Аудит Sherlock/Nethermind; дельта-нейтральный кэри, риск моста (-0.40% фрикция)",
        ),
        (
            "Midas mHYPER (Institutional Market-Neutral)",
            "midas",
            "Ethereum",
            inp.midas_mhyper_apy_pct,
            inp.midas_mhyper_tvl_usd,
            "Институциональный кураторский vault, риск контрагента/моста (-0.40% фрикция)",
        ),
    ):
        if v_apy > 0.40:
            v_net = round(max(0.0, v_apy - 0.40), 2)
            rows.append(
                YieldStackStrategyRow(
                    name=v_name,
                    rate_type="Floating",
                    gross_stacked_apr_pct=round(v_apy, 2),
                    capital_efficiency_pct=100.0,
                    net_deposit_apr_pct=v_net,
                    spread_vs_hlp_pct=round(v_net - inp.hlp_apr_pct, 2),
                    perp_leverage=1.0,
                    liq_buffer_pct=100.0,
                    key_risks=v_risk,
                    issuer_group=v_group,
                    chain=v_chain,
                    liquidity_usd=round(v_tvl, 2),
                )
            )

    # 4e. Wave-4 Live Pendle v2 Fixed-Yield Principal Tokens (Audited Allowlist, >= $2M AMM Liq / >= $500k HyperEVM)
    for pt_m in inp.pendle_pt_markets:
        if not isinstance(pt_m, dict):
            continue
        pt_implied = _f(pt_m.get("implied_apy_pct"), 0.0)
        if pt_implied <= 0.0:
            continue
        pt_group = str(pt_m.get("issuer_group") or "").strip().lower()
        pt_chain = str(pt_m.get("chain") or "Ethereum")
        pt_days = _f(pt_m.get("days_to_maturity"), 0.0)
        pt_liq = _f(pt_m.get("liquidity_usd"), 0.0)
        pt_drag = max(0.0, _f(pt_m.get("bridge_roll_drag_pct"), 0.40))
        pt_sym = str(pt_m.get("symbol") or pt_m.get("name") or "PT")
        if bool(pt_m.get("is_hype_lst")):
            pt_gross = max(0.0, pt_implied - pt_drag) + eff_hype_funding_apr
            pt_net = round(max(0.0, pt_gross) * cap_eff, 2)
            rows.append(
                YieldStackStrategyRow(
                    name=f"Pendle {pt_sym} ({pt_days:.0f}d) + Short HYPE Perp",
                    rate_type="Fixed (Pendle PT)",
                    gross_stacked_apr_pct=round(pt_gross, 2),
                    capital_efficiency_pct=round(cap_eff * 100.0, 1),
                    net_deposit_apr_pct=pt_net,
                    spread_vs_hlp_pct=round(pt_net - inp.hlp_apr_pct, 2),
                    perp_leverage=lev,
                    liq_buffer_pct=liq_buf_pct,
                    key_risks="Фикс. доходность Pendle PT-kHYPE + плавающий фандинг HYPE, ликвидность AMM",
                    issuer_group=pt_group or "kinetiq",
                    chain=pt_chain,
                    liquidity_usd=round(pt_liq, 2),
                )
            )
        else:
            pt_net = round(max(0.0, pt_implied - pt_drag), 2)
            rows.append(YieldStackStrategyRow(name=f"Pendle {pt_sym} ({pt_chain}, {pt_days:.0f}d)", rate_type="Fixed (Pendle PT)", gross_stacked_apr_pct=round(pt_implied, 2), capital_efficiency_pct=100.0, net_deposit_apr_pct=pt_net, spread_vs_hlp_pct=round(pt_net - inp.hlp_apr_pct, 2), perp_leverage=1.0, liq_buffer_pct=100.0, key_risks=f"Фикс. ставка Pendle v2 до экспирации ({pt_days:.0f}д), ликв. ${pt_liq/1e6:.2f}M, MTM при раннем выходе", issuer_group=pt_group, chain=pt_chain, liquidity_usd=round(pt_liq, 2)))
            lk = build_pendle_pt_loop_row_kwargs(pt_sym=pt_sym, pt_chain=pt_chain, pt_group=pt_group, pt_days=pt_days, pt_liq=pt_liq, pt_implied=pt_implied, pt_drag=pt_drag, hyperlend_usdc_apy_pct=inp.hyperlend_usdc_apy_pct, morpho_feusd_apy_pct=inp.morpho_feusd_apy_pct, hyperlend_usdc_utilization_pct=inp.hyperlend_usdc_utilization_pct, hlp_apr_pct=inp.hlp_apr_pct, eth_fluid_lite_usdc_apy_pct=inp.eth_fluid_lite_usdc_apy_pct, arb_morpho_gtusdgp_apy_pct=inp.arb_morpho_gtusdgp_apy_pct)
            rows.extend([YieldStackStrategyRow(**lk)] if lk is not None else [])

    # 5. Benchmarks: Passive HLP Vault & Liminal xHYPE Basis Vault
    rows.append(
        YieldStackStrategyRow(
            name="Benchmark: HLP Vault (Hyperliquidity Provider)",
            rate_type="Benchmark",
            gross_stacked_apr_pct=round(inp.hlp_apr_pct, 2),
            capital_efficiency_pct=100.0,
            net_deposit_apr_pct=round(inp.hlp_apr_pct, 2),
            spread_vs_hlp_pct=0.0,
            perp_leverage=1.0,
            liq_buffer_pct=100.0,
            key_risks="Токсичный поток / инвентарь ликвидаций (кейс JELLYJELLY), 4д lockup",
            allocatable=False,
            issuer_group="hlp",
            liquidity_usd=round(inp.hlp_tvl_usd, 2),
        )
    )
    if inp.liminal_xhype_apy_pct > 0:
        rows.append(
            YieldStackStrategyRow(
                name="Benchmark: Liminal Basis (xHYPE)",
                rate_type="Benchmark",
                gross_stacked_apr_pct=round(inp.liminal_xhype_apy_pct, 2),
                capital_efficiency_pct=100.0,
                net_deposit_apr_pct=round(inp.liminal_xhype_apy_pct, 2),
                spread_vs_hlp_pct=round(inp.liminal_xhype_apy_pct - inp.hlp_apr_pct, 2),
                perp_leverage=1.0,
                liq_buffer_pct=100.0,
                key_risks="Смарт-контракт протокола, плавающий фандинг HYPE",
                allocatable=False,
                issuer_group="liminal",
            )
        )

    rows.sort(key=lambda r: (not r.allocatable, r.rate_type == "Benchmark", -r.net_deposit_apr_pct))
    return rows


def fetch_hype_funding_30d_apr(
    client: httpx.Client,
    *,
    info_url: str = evm.HYPERCORE_INFO_URL,
    now_ms: int | None = None,
) -> tuple[float | None, float | None]:
    """Fetch trailing 7d & 30d mean annualized HYPE funding APR (%) using two <=500h chunks."""
    ref_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    day_ms = 86_400_000
    rows_by_ts: dict[int, float] = {}
    for start_ms, end_ms in (
        (ref_ms - 30 * day_ms, ref_ms - 14 * day_ms),
        (ref_ms - 14 * day_ms, ref_ms),
    ):
        try:
            r = client.post(
                info_url,
                json={"type": "fundingHistory", "coin": "HYPE", "startTime": start_ms, "endTime": end_ms},
                timeout=12.0,
            )
            if r.status_code != 200:
                continue
            payload = r.json()
            if not isinstance(payload, list):
                continue
            for item in payload:
                if not isinstance(item, dict):
                    continue
                t_val = int(_f(item.get("time"), 0.0))
                rate = _f(item.get("fundingRate"), float("nan"))
                if t_val > 0 and math.isfinite(rate):
                    rows_by_ts[t_val] = rate
        except Exception as exc:
            note_degraded(__name__, "hype_funding_30d.page", exc)
    if len(rows_by_ts) < 24:
        return None, None
    cutoff_7d = ref_ms - 7 * day_ms
    vals_30d = list(rows_by_ts.values())
    vals_7d = [v for t, v in rows_by_ts.items() if t >= cutoff_7d]
    apr_30d = (sum(vals_30d) / len(vals_30d)) * 8760.0 * 100.0 if vals_30d else 0.0
    apr_7d = (sum(vals_7d) / len(vals_7d)) * 8760.0 * 100.0 if vals_7d else apr_30d
    return round(apr_7d, 2), round(apr_30d, 2)


def _live_pendle_pt_series(raw_markets: list[dict[str, Any]], *, ref_ms: int) -> list[dict[str, Any]]:
    """Every unexpired, quoted series of the allowlisted PTs, before any entry filter."""
    out: list[dict[str, Any]] = []
    for m in raw_markets:
        if not isinstance(m, dict):
            continue
        chain_id = int(_f(m.get("chainId"), 0.0))
        if chain_id not in _CHAIN_ID_NAMES:
            continue
        name = str(m.get("name") or m.get("symbol") or "").strip()
        sym_up = name.upper()
        if not sym_up:
            continue
        # Reject any excluded trap protocol/asset before allowlist matching
        if any(ex in sym_up for ex in EXCLUDED_ASSETS):
            continue
        details = m["details"] if isinstance(m.get("details"), dict) else m
        # Always a fraction: a deep depeg quotes 15.6 (1 560% a year), which must not read as 15.6%.
        implied_pct = _f(details.get("impliedApy"), _f(m.get("impliedApy"), 0.0)) * 100.0
        if implied_pct <= 0.0:
            continue
        liq_raw = details.get("liquidity", m.get("liquidity"))
        liq_usd = _f(liq_raw.get("usd") if isinstance(liq_raw, dict) else liq_raw, 0.0)
        tvl_raw = details.get("totalTvl", m.get("totalTvl"))
        tvl_usd = _f(tvl_raw.get("usd") if isinstance(tvl_raw, dict) else tvl_raw, liq_usd)
        expiry_raw = m.get("expiry")
        ttm_days = 0.0
        if isinstance(expiry_raw, (int, float)) and expiry_raw > 0:
            exp_ms = int(expiry_raw * 1000) if expiry_raw < 10_000_000_000 else int(expiry_raw)
            ttm_days = (exp_ms - ref_ms) / 86_400_000.0
        elif isinstance(expiry_raw, str) and expiry_raw.strip():
            try:
                dt_exp = datetime.fromisoformat(expiry_raw.strip().replace("Z", "+00:00"))
                ttm_days = (dt_exp.timestamp() * 1000.0 - ref_ms) / 86_400_000.0
            except ValueError:
                ttm_days = 0.0
        if ttm_days <= 0.0:
            continue
        matched: tuple[str, float, bool] | None = None
        for token_sub, group, drag_pct, is_hype_lst in _PENDLE_PT_ALLOWLIST:
            if token_sub in sym_up:
                matched = (group, drag_pct, is_hype_lst)
                break
        if matched is None:
            continue
        issuer_group, drag_pct, is_hype_lst = matched
        if is_hype_lst and chain_id != 999:
            continue
        out.append(
            {
                "symbol": name if sym_up.startswith("PT-") else f"PT-{name}",
                "issuer_group": issuer_group,
                "chain": _CHAIN_ID_NAMES[chain_id],
                "chain_id": chain_id,
                "implied_pct": implied_pct,
                "drag_pct": drag_pct,
                "liq_usd": liq_usd,
                "tvl_usd": tvl_usd,
                "ttm_days": ttm_days,
                "is_hype_lst": is_hype_lst,
            }
        )
    return out


def parse_pendle_v2_pt_marks(raw_markets: list[dict[str, Any]], *, now_ms: int | None = None) -> list[dict[str, Any]]:
    """Live net yield of every allowlisted stable PT series, whatever its yield, liquidity or days to maturity.

    The entry filters keep a depegged or drained PT from being bought. A lot already held must still be marked at
    its price, or its loss never reaches the NAV.
    """
    ref_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    return [
        {
            "symbol": s["symbol"],
            "issuer_group": s["issuer_group"],
            "chain": s["chain"],
            "net_apr_pct": round(s["implied_pct"] - s["drag_pct"], 2),
            "liquidity_usd": round(s["liq_usd"], 2),
            "maturity_ms": int(ref_ms + s["ttm_days"] * 86_400_000.0),
        }
        for s in _live_pendle_pt_series(raw_markets, ref_ms=ref_ms)
        if not s["is_hype_lst"] and s["liq_usd"] > 0.0
    ]


def parse_pendle_v2_pt_markets(
    raw_markets: list[dict[str, Any]],
    *,
    now_ms: int | None = None,
    min_liquidity_usd: float = MIN_PENDLE_PT_LIQUIDITY_USD,
    min_hyperevm_liquidity_usd: float = MIN_HYPEREVM_PENDLE_PT_LIQUIDITY_USD,
    min_ttm_days: float = MIN_PENDLE_PT_TTM_DAYS,
    max_ttm_days: float = MAX_PENDLE_PT_TTM_DAYS,
) -> list[dict[str, Any]]:
    """Filter Pendle v2 `/core/v1/markets/all` entries to audited, liquid, non-trap fixed-yield PTs."""
    ref_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    best_by_group: dict[str, dict[str, Any]] = {}
    for s in _live_pendle_pt_series(raw_markets, ref_ms=ref_ms):
        if not (MIN_PENDLE_PT_IMPLIED_PCT <= s["implied_pct"] <= MAX_PENDLE_PT_IMPLIED_PCT):
            continue
        if not (min_ttm_days <= s["ttm_days"] <= max_ttm_days):
            continue
        if s["liq_usd"] < (min_hyperevm_liquidity_usd if s["is_hype_lst"] else min_liquidity_usd):
            continue
        issuer_group = s["issuer_group"]
        row = {
            "symbol": s["symbol"],
            "issuer_group": issuer_group,
            "chain": s["chain"],
            "chain_id": s["chain_id"],
            "implied_apy_pct": round(s["implied_pct"], 2),
            "bridge_roll_drag_pct": s["drag_pct"],
            "net_deposit_apr_pct": round(max(0.0, s["implied_pct"] - s["drag_pct"]), 2),
            "liquidity_usd": round(s["liq_usd"], 2),
            "tvl_usd": round(s["tvl_usd"], 2),
            "days_to_maturity": round(s["ttm_days"], 1),
            "is_hype_lst": s["is_hype_lst"],
        }
        prev = best_by_group.get(issuer_group)
        if prev is None or (row["days_to_maturity"] >= 20.0 and row["liquidity_usd"] >= 2_000_000.0, row["implied_apy_pct"], row["liquidity_usd"]) > (prev["days_to_maturity"] >= 20.0 and prev["liquidity_usd"] >= 2_000_000.0, prev["implied_apy_pct"], prev["liquidity_usd"]):
            best_by_group[issuer_group] = row
    return sorted(best_by_group.values(), key=lambda r: (-r["net_deposit_apr_pct"], -r["liquidity_usd"]))


def fetch_pendle_v2_pt_markets(
    client: httpx.Client,
    *,
    pendle_url: str = PENDLE_V2_MARKETS_ALL_URL,
    now_ms: int | None = None,
) -> tuple[bool, list[dict[str, Any]], list[dict[str, Any]]]:
    """``(feed ok, PTs open to new money, marks of every live series)`` from Pendle v2.

    An outage returns ``(False, [], [])``: the allocator then keeps held PTs at their last mark.
    """
    try:
        r = client.get(pendle_url, timeout=15.0)
        if r.status_code != 200:
            raise RuntimeError(f"Pendle markets HTTP {r.status_code}")
        payload = r.json()
        raw_list = payload.get("markets") if isinstance(payload, dict) else payload
        if not isinstance(raw_list, list) or not raw_list:
            raise RuntimeError("Pendle markets payload is empty or malformed")
        return True, parse_pendle_v2_pt_markets(raw_list, now_ms=now_ms), parse_pendle_v2_pt_marks(raw_list, now_ms=now_ms)
    except Exception as exc:
        warn_degraded(__name__, "pendle_pt_markets", exc)
        return False, [], []


def fetch_hyperevm_yield_inputs(
    client: httpx.Client,
    *,
    defillama_url: str = DEFILLAMA_POOLS_URL,
    defillama_lend_borrow_url: str = DEFILLAMA_LEND_BORROW_URL,
    pendle_url: str = PENDLE_V2_MARKETS_ALL_URL,
    ethena_url: str = ETHENA_YIELD_API_URL,
    info_url: str = evm.HYPERCORE_INFO_URL,
    min_yield_stack_tvl_usd: float = 2_000_000.0,
) -> HyperEvmYieldInputs:
    """Fetch live HyperEVM + vetted cross-chain/Pendle v2 yields, liquid borrow rates, and HYPE perp funding."""
    now_ms = int(time.time() * 1000)
    perps, _ = evm.fetch_hypercore_markets(client, info_url=info_url)
    hype = perps.get("HYPE") or {}
    hype_px = _f(hype.get("mark_px"))
    hype_apr = _f(hype.get("funding_hourly")) * 8760.0 * 100.0
    hype_apr_7d_opt, hype_apr_30d_opt = fetch_hype_funding_30d_apr(client, info_url=info_url, now_ms=now_ms)
    hype_30d_available = hype_apr_30d_opt is not None
    hype_apr_7d = float(hype_apr_7d_opt) if hype_apr_7d_opt is not None else 0.0
    hype_apr_30d = float(hype_apr_30d_opt) if hype_apr_30d_opt is not None else 0.0

    # Live Pendle Boros HYPE fixed market (longest active >= 7 days with highest OI)
    boros_name = "—"
    boros_bid: float | None = None
    boros_days = 0.0
    try:
        _, b_mkts = boros.fetch_boros_active_markets(client)
        hype_mkts = [
            m
            for m in b_mkts
            if m.is_hyperliquid
            and not m.is_spread_market
            and m.underlying == "HYPE"
            and m.days_to_maturity >= 7.0
            and m.is_actionable
            and m.best_bid_apr_pct is not None
            and m.best_bid_apr_pct > 0.0
        ]
        if hype_mkts:
            best = max(hype_mkts, key=lambda m: m.notional_oi)
            boros_name = best.name
            boros_bid = best.best_bid_apr_pct
            boros_days = best.days_to_maturity
    except Exception as exc:
        note_degraded(__name__, "boros_hype_market", exc)

    # Live DeFiLlama Hyperliquid L1 / HyperEVM + vetted cross-chain pools
    khype_apy = khype_tvl = sthype_apy = sthype_tvl = 0.0
    morpho_feusd_apy = morpho_feusd_tvl = hyperlend_khype_tvl = felix_whype_tvl = 0.0
    hyperlend_usdc_apy = hyperlend_usdc_tvl = felix_usdc_apy = felix_usdc_tvl = 0.0
    felix_stab_apy = felix_stab_tvl = 0.0
    hl_earn_usdc_apy = hl_earn_usdc_tvl = 0.0
    liminal_apy = liminal_limusd_apy = liminal_limusd_tvl = 0.0
    valantis_sthype_apy = valantis_sthype_tvl = 0.0
    hyperbeat_usdc_apy = hyperbeat_usdc_tvl = 0.0
    morpho_feusdt0_apy = morpho_feusdt0_tvl = 0.0
    hlp_apr = hlp_tvl = 0.0
    susde_dl_apy = susde_dl_tvl = 0.0
    arb_morpho_gtusdgp_apy = arb_morpho_gtusdgp_tvl = 0.0
    eth_fluid_lite_usdc_apy = eth_fluid_lite_usdc_tvl = 0.0
    axis_susdx_apy = axis_susdx_tvl = 0.0
    tori_strusd_apy = tori_strusd_tvl = 0.0
    midas_mhyper_apy = midas_mhyper_tvl = 0.0
    hyperlend_usdc_pool_id = ""
    loop_stable_borrow_pool_ids: set[str] = set()
    limusd_borrow_pool_ids: set[str] = set()

    rl = get_defillama(client, defillama_url, timeout=25.0)
    if rl.status_code != 200:
        raise RuntimeError(f"DeFiLlama pools fetch failed with HTTP {rl.status_code}; refusing to emit zero yields")
    dl_payload = rl.json()
    dl_pools = (dl_payload or {}).get("data") if isinstance(dl_payload, dict) else None
    if not isinstance(dl_pools, list) or not dl_pools:
        raise RuntimeError("DeFiLlama pools payload is empty or malformed; refusing to emit zero yields")
    for p in dl_pools:
        if not isinstance(p, dict):
            continue
        proj = str(p.get("project") or "").lower()
        if proj in EXCLUDED_PROTOCOLS or any(excl in proj for excl in ("resolv", "3jane", "apyx", "forest-road", "d2-finance")):
            continue
        sym = str(p.get("symbol") or "").upper()
        if sym in EXCLUDED_ASSETS or any(ex in sym for ex in ("STUSDS", "SUSDFR", "APYUSD", "APXUSD")):
            continue
        chain = str(p.get("chain") or "").lower()
        pool_id = str(p.get("pool") or "")
        tvl = _f(p.get("tvlUsd"))
        raw_apy = _f(p.get("apy"))
        mean30_apy = _f(p.get("apyMean30d"), 0.0)
        # Conservative 30d-mean smoothing prevents 1-day utilization/reward spikes (e.g. HyperLend 9.3%,
        # Morpho ROXLIM 11.5%, LHYPE 9.2%) from poisoning Tier-0 or Yield Stack hurdles.
        apy = min(raw_apy, mean30_apy) if mean30_apy > 0.0 else raw_apy
        if "hyperliquid" not in chain and "hyperevm" not in chain:
            # Extract allowlisted audited cross-chain institutional stable/delta-neutral vaults (zero extra network calls)
            il_risk = str(p.get("ilRisk") or "no").strip().lower()
            apy_base_raw = p.get("apyBase")
            organic_ok = (
                apy_base_raw is None
                or raw_apy <= 0.0
                or (_f(apy_base_raw, 0.0) / max(raw_apy, 1e-9)) >= 0.50
            )
            if tvl < MIN_CROSS_CHAIN_VAULT_TVL_USD or il_risk != "no" or not organic_ok or apy <= 0.0:
                continue
            if proj == "ethena-usde" and sym == "SUSDE" and tvl >= susde_dl_tvl:
                susde_dl_apy, susde_dl_tvl = apy, tvl
            elif chain == "arbitrum" and proj == "morpho-blue" and sym in ("GTUSDGP", "BBQUSDG") and tvl >= arb_morpho_gtusdgp_tvl:
                arb_morpho_gtusdgp_apy, arb_morpho_gtusdgp_tvl = apy, tvl
            elif chain == "ethereum" and proj == "fluid-lite" and sym == "USDC" and tvl >= eth_fluid_lite_usdc_tvl:
                eth_fluid_lite_usdc_apy, eth_fluid_lite_usdc_tvl = apy, tvl
            elif chain == "ethereum" and "axis" in proj and "SUSDX" in sym and tvl >= axis_susdx_tvl:
                axis_susdx_apy, axis_susdx_tvl = apy, tvl
            elif chain == "ethereum" and "tori" in proj and "STRUSD" in sym and tvl >= tori_strusd_tvl:
                tori_strusd_apy, tori_strusd_tvl = apy, tvl
            elif chain == "ethereum" and "midas" in proj and sym in ("MHYPER", "MFONE") and tvl >= midas_mhyper_tvl:
                midas_mhyper_apy, midas_mhyper_tvl = apy, tvl
            continue
        if proj == "kinetiq-khype" and sym == "KHYPE" and tvl >= khype_tvl:
            khype_apy, khype_tvl = apy, tvl
        elif proj == "sthype" and sym == "STHYPE" and tvl >= sthype_tvl:
            sthype_apy, sthype_tvl = apy, tvl
        elif "valantis" in proj and "STHYPE" in sym and tvl >= min_yield_stack_tvl_usd and tvl >= valantis_sthype_tvl:
            valantis_sthype_apy, valantis_sthype_tvl = apy, tvl
        elif proj == "hyperliquid-earn" and "USDC" in sym and tvl >= hl_earn_usdc_tvl:
            hl_earn_usdc_apy, hl_earn_usdc_tvl = apy, tvl
        elif "hyperbeat" in proj and "USDC" in sym and tvl >= hyperbeat_usdc_tvl:
            hyperbeat_usdc_apy, hyperbeat_usdc_tvl = apy, tvl
        elif proj == "morpho-blue" and "FEUSDT0" in sym and tvl > morpho_feusdt0_tvl:
            morpho_feusdt0_apy, morpho_feusdt0_tvl = apy, tvl
        elif proj == "morpho-blue" and "FEUSD" in sym and tvl >= min_yield_stack_tvl_usd and tvl > morpho_feusd_tvl:
            morpho_feusd_apy, morpho_feusd_tvl = apy, tvl
            if pool_id:
                loop_stable_borrow_pool_ids.add(pool_id)
        elif proj == "morpho-blue" and "KHYPE" in sym and pool_id and tvl >= min_yield_stack_tvl_usd:
            # Morpho Blue liquid kHYPE-collateralized stablecoin debt market (exclude <$2M dust pools!)
            loop_stable_borrow_pool_ids.add(pool_id)
        elif proj == "morpho-blue" and "LIMUSD" in sym and pool_id and tvl >= min_yield_stack_tvl_usd:
            limusd_borrow_pool_ids.add(pool_id)
        elif proj == "hyperlend-pooled" and sym == "KHYPE":
            # Collateral supply TVL only: do NOT treat kHYPE token borrow APR as stablecoin debt cost
            hyperlend_khype_tvl = max(hyperlend_khype_tvl, tvl)
        elif proj == "hyperlend-pooled" and any(s in sym for s in ("USDC", "USDT", "USDXL", "FEUSD")) and tvl > hyperlend_usdc_tvl:
            hyperlend_usdc_apy, hyperlend_usdc_tvl = apy, tvl
            hyperlend_usdc_pool_id = pool_id
            if pool_id and tvl >= min_yield_stack_tvl_usd:
                loop_stable_borrow_pool_ids.add(pool_id)
        elif proj == "felix-cdp" and sym == "WHYPE":
            felix_whype_tvl = max(felix_whype_tvl, tvl)
            if pool_id and tvl >= min_yield_stack_tvl_usd:
                loop_stable_borrow_pool_ids.add(pool_id)
        elif proj == "felix-cdp" and "KHYPE" in sym and pool_id and tvl >= min_yield_stack_tvl_usd:
            loop_stable_borrow_pool_ids.add(pool_id)
        elif proj in ("felix-cdp", "felix") and sym == "FEUSD" and tvl > felix_stab_tvl:
            # Separate Felix CDP FEUSD Stability Pool from pure USDC lending while preserving fallback
            felix_stab_apy, felix_stab_tvl = apy, tvl
            if pool_id and tvl >= min_yield_stack_tvl_usd:
                loop_stable_borrow_pool_ids.add(pool_id)
        elif proj in ("felix-cdp", "felix") and any(s in sym for s in ("USDC", "USDXL", "USDT")) and tvl > felix_usdc_tvl:
            felix_usdc_apy, felix_usdc_tvl = apy, tvl
            if pool_id and tvl >= min_yield_stack_tvl_usd:
                loop_stable_borrow_pool_ids.add(pool_id)
        elif proj == "liminal-basis" and "LIMUSD" in sym and tvl >= min_yield_stack_tvl_usd and tvl >= liminal_limusd_tvl:
            liminal_limusd_apy, liminal_limusd_tvl = apy, tvl
        elif proj == "liminal-basis" and "HYPE" in sym:
            liminal_apy = max(liminal_apy, apy)
        elif proj == "hyperliquid-hlp" and tvl >= hlp_tvl:
            hlp_apr, hlp_tvl = apy, tvl

    # Preserve backward compatibility if a snapshot only provides Felix FEUSD without pure Felix USDC
    if felix_usdc_tvl <= 0.0 and felix_stab_tvl > 0.0:
        felix_usdc_apy, felix_usdc_tvl = felix_stab_apy, felix_stab_tvl

    # Optional live DeFiLlama /lendBorrow lookup for real liquid borrow APRs & pool utilization guards
    liquid_khype_borrow_aprs: list[float] = []
    rejected_khype_borrow_aprs: list[float] = []
    liquid_limusd_borrow_aprs: list[float] = []
    rejected_limusd_borrow_aprs: list[float] = []
    # A pool whose utilization is unknown (feed down, no row, no totals) is not fit for use: None, never 0%.
    hyperlend_usdc_util_pct: float | None = None
    try:
        rlb = get_defillama(client, defillama_lend_borrow_url, timeout=20.0)
        if rlb.status_code != 200:
            note_degraded(__name__, "hyperlend_reserves", RuntimeError(f"lendBorrow HTTP {rlb.status_code}"))
        else:
            lb_rows = rlb.json()
            if isinstance(lb_rows, dict):
                lb_rows = lb_rows.get("data")
            if isinstance(lb_rows, list):
                for row in lb_rows:
                    if not isinstance(row, dict):
                        continue
                    pid = str(row.get("pool") or "")
                    if not pid:
                        continue
                    b_base = _f(row.get("apyBaseBorrow"), 0.0)
                    b_rew = _f(row.get("apyRewardBorrow"), 0.0)
                    net_b = max(0.0, b_base - b_rew) if b_base > 0.0 else 0.0
                    tot_sup = _f(row.get("totalSupplyUsd"), 0.0)
                    tot_bor = _f(row.get("totalBorrowUsd"), 0.0)
                    util_pct = (
                        min(100.0, max(0.0, (tot_bor / tot_sup) * 100.0))
                        if (tot_sup > 0.0 and tot_bor >= 0.0)
                        else None
                    )
                    util_ok = util_pct is not None and util_pct <= BORROW_POOL_MAX_UTILIZATION_PCT
                    if pid in loop_stable_borrow_pool_ids and net_b > 0.0:
                        if util_ok and tot_sup >= min_yield_stack_tvl_usd:
                            liquid_khype_borrow_aprs.append(net_b)
                        else:
                            rejected_khype_borrow_aprs.append(net_b)
                    if pid in limusd_borrow_pool_ids and net_b > 0.0:
                        (liquid_limusd_borrow_aprs if util_ok else rejected_limusd_borrow_aprs).append(net_b)
                    if pid == hyperlend_usdc_pool_id:
                        hyperlend_usdc_util_pct = util_pct
    except Exception as exc:
        note_degraded(__name__, "hyperlend_reserves", exc)
    khype_borrow_pool_unavailable = not liquid_khype_borrow_aprs
    if liquid_khype_borrow_aprs:
        khype_borrow_apr = min(liquid_khype_borrow_aprs)
    elif rejected_khype_borrow_aprs:
        khype_borrow_apr = min(rejected_khype_borrow_aprs)
    else:
        khype_borrow_apr = 0.0
    limusd_borrow_apr = min(liquid_limusd_borrow_aprs or rejected_limusd_borrow_aprs or [0.0])
    hyperlend_util_gated = hyperlend_usdc_util_pct is None or hyperlend_usdc_util_pct > HYPERLEND_MAX_SAFE_UTILIZATION_PCT

    # Optional live Ethena sUSDe 30d yield lookup (falls back to DefiLlama SUSDE)
    susde_live_apr = susde_dl_apy
    try:
        re_ethena = client.get(ethena_url, timeout=8.0)
        if re_ethena.status_code == 200:
            ep = re_ethena.json()
            if isinstance(ep, dict):
                e30 = ep.get("avg30dSusdeYield")
                e30_v = _f(e30.get("value") if isinstance(e30, dict) else e30, 0.0)
                if 0.0 < e30_v <= 40.0:
                    susde_live_apr = e30_v
    except Exception as exc:
        note_degraded(__name__, "ethena_susde_apr", exc)

    # Optional live Pendle v2 fixed-yield PT markets
    pendle_ok, pendle_pts, pendle_marks = fetch_pendle_v2_pt_markets(client, pendle_url=pendle_url, now_ms=now_ms)

    return HyperEvmYieldInputs(
        observed_at_ms=now_ms,
        hype_mark_px=round(hype_px, 4),
        hype_funding_apr_pct=round(hype_apr, 2),
        boros_hype_market_name=boros_name,
        boros_hype_fixed_bid_apr_pct=boros_bid,
        boros_hype_days_to_maturity=round(boros_days, 1),
        khype_apy_pct=round(khype_apy, 2),
        khype_tvl_usd=round(khype_tvl, 2),
        sthype_apy_pct=round(sthype_apy, 2),
        sthype_tvl_usd=round(sthype_tvl, 2),
        morpho_feusd_apy_pct=round(morpho_feusd_apy, 2),
        morpho_feusd_tvl_usd=round(morpho_feusd_tvl, 2),
        hyperlend_khype_tvl_usd=round(hyperlend_khype_tvl, 2),
        felix_whype_tvl_usd=round(felix_whype_tvl, 2),
        liminal_xhype_apy_pct=round(liminal_apy, 2),
        hlp_apr_pct=round(hlp_apr, 2),
        hlp_tvl_usd=round(hlp_tvl, 2),
        hyperlend_usdc_apy_pct=round(hyperlend_usdc_apy, 2),
        hyperlend_usdc_tvl_usd=round(hyperlend_usdc_tvl, 2),
        felix_usdc_apy_pct=round(felix_usdc_apy, 2),
        felix_usdc_tvl_usd=round(felix_usdc_tvl, 2),
        khype_borrow_apr_pct=round(khype_borrow_apr, 2),
        khype_borrow_pool_unavailable=khype_borrow_pool_unavailable,
        limusd_borrow_apr_pct=round(limusd_borrow_apr, 2),
        limusd_borrow_pool_unavailable=not liquid_limusd_borrow_aprs,
        hyperlend_usdc_utilization_pct=None if hyperlend_usdc_util_pct is None else round(hyperlend_usdc_util_pct, 2),
        hyperlend_usdc_utilization_gated=hyperlend_util_gated,
        felix_feusd_stability_apy_pct=round(felix_stab_apy, 2),
        felix_feusd_stability_tvl_usd=round(felix_stab_tvl, 2),
        hyperliquid_earn_usdc_apy_pct=round(hl_earn_usdc_apy, 2),
        hyperliquid_earn_usdc_tvl_usd=round(hl_earn_usdc_tvl, 2),
        liminal_limusd_apy_pct=round(liminal_limusd_apy, 2),
        liminal_limusd_tvl_usd=round(liminal_limusd_tvl, 2),
        valantis_sthype_apy_pct=round(valantis_sthype_apy, 2),
        valantis_sthype_tvl_usd=round(valantis_sthype_tvl, 2),
        hyperbeat_usdc_apy_pct=round(hyperbeat_usdc_apy, 2),
        hyperbeat_usdc_tvl_usd=round(hyperbeat_usdc_tvl, 2),
        morpho_feusdt0_apy_pct=round(morpho_feusdt0_apy, 2),
        morpho_feusdt0_tvl_usd=round(morpho_feusdt0_tvl, 2),
        hype_funding_7d_apr_pct=round(hype_apr_7d, 2),
        hype_funding_30d_apr_pct=round(hype_apr_30d, 2),
        hype_funding_30d_available=hype_30d_available,
        susde_live_apr_pct=round(susde_live_apr, 2),
        arb_morpho_gtusdgp_apy_pct=round(arb_morpho_gtusdgp_apy, 2),
        arb_morpho_gtusdgp_tvl_usd=round(arb_morpho_gtusdgp_tvl, 2),
        eth_fluid_lite_usdc_apy_pct=round(eth_fluid_lite_usdc_apy, 2),
        eth_fluid_lite_usdc_tvl_usd=round(eth_fluid_lite_usdc_tvl, 2),
        axis_susdx_apy_pct=round(axis_susdx_apy, 2),
        axis_susdx_tvl_usd=round(axis_susdx_tvl, 2),
        tori_strusd_apy_pct=round(tori_strusd_apy, 2),
        tori_strusd_tvl_usd=round(tori_strusd_tvl, 2),
        midas_mhyper_apy_pct=round(midas_mhyper_apy, 2),
        midas_mhyper_tvl_usd=round(midas_mhyper_tvl, 2),
        pendle_feed_ok=pendle_ok,
        pendle_pt_markets=tuple(pendle_pts),
        pendle_pt_marks=tuple(pendle_marks),
    )


def run_hyperevm_yield_stack_scan(
    client: httpx.Client | None = None,
    *,
    perp_leverage: float = 2.0,
    loop_ltv: float = 0.50,
    assumed_stable_borrow_apr_pct: float = 3.5,
) -> HyperEvmYieldSnapshot:
    own = client is None
    c = client or make_client(timeout=25.0, retries=2)
    try:
        inp = fetch_hyperevm_yield_inputs(c)
    finally:
        if own:
            c.close()
    strats = build_hyperevm_yield_strategies(
        inp,
        perp_leverage=perp_leverage,
        loop_ltv=loop_ltv,
        assumed_stable_borrow_apr_pct=assumed_stable_borrow_apr_pct,
    )
    return HyperEvmYieldSnapshot(inputs=inp, strategies=strats)


# --------------------------------------------------------------------------- Reporting


def format_yield_stack_markdown(snap: HyperEvmYieldSnapshot) -> str:
    i = snap.inputs
    ts = datetime.fromtimestamp(i.observed_at_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    bfix = f"`{i.boros_hype_fixed_bid_apr_pct:+.2f}%` ({i.boros_hype_market_name}, {i.boros_hype_days_to_maturity:.1f}д)" if i.boros_hype_fixed_bid_apr_pct is not None else "—"
    lines = [
        f"# HyperEVM Composable Delta-Neutral Yield Stack · kHYPE / Felix / HyperLend / Boros ({ts})",
        "",
        f"- **Живые ставки:** `HYPE` Mark `${i.hype_mark_px:.2f}` · HYPE Perp Funding **`{i.hype_funding_apr_pct:+.2f}% APR`** · Pendle Boros Fix: {bfix}",
        f"- **TVL экосистемы HyperEVM:** `kHYPE` `${i.khype_tvl_usd/1e6:,.1f}M` (`{i.khype_apy_pct:.2f}%`), `stHYPE` `${i.sthype_tvl_usd/1e6:,.1f}M` (`{i.sthype_apy_pct:.2f}%`), `HyperLend kHYPE` `${i.hyperlend_khype_tvl_usd/1e6:,.1f}M`, `Felix WHYPE` `${i.felix_whype_tvl_usd/1e6:,.1f}M`, `Morpho FEUSDCV2` `${i.morpho_feusd_tvl_usd/1e6:,.1f}M` (`{i.morpho_feusd_apy_pct:.2f}%`), **HLP** `${i.hlp_tvl_usd/1e6:,.1f}M` (**`{i.hlp_apr_pct:.2f}%`**).",
        "",
        "## Сравнение дельта-нейтральных связок (с учётом расщепления маржи и буфера ликвидации)",
        "",
        "| Стратегия | Тип ставки | Gross APR (на ногу) | Эфф. капитала | **Чистый APR на депозит** | vs HLP | Плечо | Буфер ликв. | Главные риски |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in snap.strategies:
        lines.append(
            f"| **{s.name}** | `{s.rate_type}` | {s.gross_stacked_apr_pct:+.2f}% | {s.capital_efficiency_pct:.1f}% | "
            f"**{s.net_deposit_apr_pct:+.2f}%** | {s.spread_vs_hlp_pct:+.2f}% | {s.perp_leverage:.1f}x | "
            f"{s.liq_buffer_pct:.0f}% | {s.key_risks} |"
        )
    return "\n".join(lines) + "\n"


def format_yield_stack_telegram_rich_html(snap: HyperEvmYieldSnapshot) -> str:
    i = snap.inputs
    ts = datetime.fromtimestamp(i.observed_at_ms / 1000, tz=timezone.utc).strftime("%d.%m %H:%M UTC")
    rows = [
        '<tr><th align="left">Связка HyperEVM</th><th align="right">Net APR</th><th align="right">Эфф. кап.</th><th align="right">Буфер</th></tr>'
    ]
    for s in snap.strategies:
        rows.append(
            "<tr>"
            f'<td align="left"><b>{html.escape(s.name)}</b></td>'
            f'<td align="right"><b>{s.net_deposit_apr_pct:+.2f}%</b></td>'
            f'<td align="right">{s.capital_efficiency_pct:.0f}%</td>'
            f'<td align="right">{s.liq_buffer_pct:.0f}%</td>'
            "</tr>"
        )
    return (
        f"<h1>⛓️ HyperEVM Delta-Neutral Yield Stack · {html.escape(ts)}</h1>"
        f"<p><b>HYPE Funding:</b> {i.hype_funding_apr_pct:+.2f}% · <b>kHYPE:</b> {i.khype_apy_pct:.2f}% · "
        f"<b>Boros Fix:</b> {i.boros_hype_fixed_bid_apr_pct or 0:+.2f}% · <b>HLP:</b> {i.hlp_apr_pct:.2f}%</p>"
        f'<table bordered striped>{"".join(rows)}</table>'
        "<footer>100% read-only калькулятор kHYPE / stHYPE + Short HYPE + Pendle Boros + Felix/HyperLend</footer>"
    )
