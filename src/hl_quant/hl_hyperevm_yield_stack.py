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

from hl_quant import hl_boros_fixed_funding as boros
from hl_quant import hl_hyperevm_defi as evm

DEFILLAMA_POOLS_URL = "https://yields.llama.fi/pools"
DEFILLAMA_LEND_BORROW_URL = "https://yields.llama.fi/lendBorrow"
# Hard-excluded protocols after verified security exploits (Resolv USR/RLP $23M exploit, Mar 2026)
EXCLUDED_PROTOCOLS: frozenset[str] = frozenset({"resolv", "resolv-usr", "resolv-rlp"})
HYPERLEND_MAX_SAFE_UTILIZATION_PCT = 88.0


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
    limusd_borrow_apr_pct: float = 0.0
    hyperlend_usdc_utilization_pct: float = 0.0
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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class YieldStackStrategyRow:
    name: str
    rate_type: str  # "Fixed (Boros)" | "Floating" | "Benchmark" | "Blocked (Neg-Carry)"
    gross_stacked_apr_pct: float  # on hedged notional
    capital_efficiency_pct: float  # % of total deposit deployed as hedged notional (e.g. 66.7% at 2x perp margin)
    net_deposit_apr_pct: float  # true net APR on total $ deposit after margin split & borrow cost
    spread_vs_hlp_pct: float
    perp_leverage: float
    liq_buffer_pct: float  # approximate % upward HYPE rally before short perp margin hits liquidation
    key_risks: str
    allocatable: bool = True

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
    """Return False when a lending pool is utilization-gated (e.g. HyperLend USDC > 88% utilization)."""
    if not isinstance(inputs, dict):
        return True
    if apy_key == "hyperlend_usdc_apy_pct":
        if bool(inputs.get("hyperlend_usdc_utilization_gated")):
            return False
        util_pct = _f(inputs.get("hyperlend_usdc_utilization_pct"), 0.0)
        if util_pct > HYPERLEND_MAX_SAFE_UTILIZATION_PCT:
            return False
    return True


@dataclass(frozen=True, slots=True)
class HyperEvmYieldSnapshot:
    inputs: HyperEvmYieldInputs
    strategies: list[YieldStackStrategyRow]

    def to_dict(self) -> dict[str, Any]:
        return {
            "inputs": self.inputs.to_dict(),
            "strategies": [s.to_dict() for s in self.strategies],
        }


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
    net_boros_leg_apr = (float(inp.boros_hype_fixed_bid_apr_pct) - boros_fee_apr) if has_boros else None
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
            )
        )

    # 2. Floating Delta-Neutral: kHYPE + Short HYPE Perp
    gross_flt = inp.khype_apy_pct + inp.hype_funding_apr_pct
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
    loop_flt_net = inp.khype_apy_pct + inp.hype_funding_apr_pct - borrow_drag
    loop_fix_net = (
        (inp.khype_apy_pct + net_boros_leg_apr - borrow_drag) * loop_boros_eff
        if (net_boros_leg_apr is not None and net_boros_leg_apr > 0.0)
        else -math.inf
    )
    use_boros_loop = loop_fix_net > loop_flt_net
    gross_loop = inp.khype_apy_pct + (float(net_boros_leg_apr) if use_boros_loop and net_boros_leg_apr is not None else inp.hype_funding_apr_pct)
    net_loop = loop_fix_net if use_boros_loop else loop_flt_net
    loop_cap_eff = round(loop_boros_eff * 100.0, 1) if use_boros_loop else 100.0
    loop_lev = round(1.0 / max(loop_ltv, 0.1), 1)
    loop_liq_buf = round(
        max(0.0, min(_perp_liq_buffer_pct(loop_lev, perp_mmr), (1.0 - loop_ltv / 0.78) * 100.0)), 1
    )
    negative_carry_loop = bool(live_borrow_apr > 0.0 and live_borrow_apr >= (inp.khype_apy_pct + max(0.0, inp.hype_funding_apr_pct)))
    loop_risks = (
        f"NEGATIVE-CARRY LOOP BLOCKED (live borrow {live_borrow_apr:.2f}% >= gross carry); не лупить!"
        if negative_carry_loop
        else "Двусторонний риск ликвидации (обвал HYPE на CDP + ралли HYPE на перпе), рост borrow rate"
    )
    rows.append(
        YieldStackStrategyRow(
            name=f"Composable Loop: kHYPE -> Felix/HyperLend ({int(loop_ltv*100)}% LTV) -> Short HYPE",
            rate_type="Blocked (Neg-Carry)" if negative_carry_loop else ("Fixed (Boros)" if use_boros_loop else "Floating"),
            gross_stacked_apr_pct=round(gross_loop, 2),
            capital_efficiency_pct=loop_cap_eff,
            net_deposit_apr_pct=round(net_loop, 2),
            spread_vs_hlp_pct=round(net_loop - inp.hlp_apr_pct, 2),
            perp_leverage=loop_lev,
            liq_buffer_pct=loop_liq_buf,
            key_risks=loop_risks,
            allocatable=not negative_carry_loop,
        )
    )

    # 4. Alternative LST: stHYPE + Short HYPE (+ Boros Fixed ONLY when net Boros beats floating)
    st_flt_net = (inp.sthype_apy_pct + inp.hype_funding_apr_pct) * cap_eff
    st_fix_net = (
        (inp.sthype_apy_pct + net_boros_leg_apr) * boros_cap_eff
        if (net_boros_leg_apr is not None and net_boros_leg_apr > 0.0)
        else -math.inf
    )
    use_boros_st = st_fix_net > st_flt_net
    gross_st = inp.sthype_apy_pct + (float(net_boros_leg_apr) if use_boros_st and net_boros_leg_apr is not None else inp.hype_funding_apr_pct)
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
        )
    )

    # 4b. Valantis stHYPE Restaking + Short HYPE (when live APY available)
    if inp.valantis_sthype_apy_pct > 0.0:
        val_gross = inp.valantis_sthype_apy_pct + inp.hype_funding_apr_pct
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
            )
        )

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
            )
        )

    rows.sort(key=lambda r: (not r.allocatable, r.rate_type == "Benchmark", -r.net_deposit_apr_pct))
    return rows


def fetch_hyperevm_yield_inputs(
    client: httpx.Client,
    *,
    defillama_url: str = DEFILLAMA_POOLS_URL,
    defillama_lend_borrow_url: str = DEFILLAMA_LEND_BORROW_URL,
    info_url: str = evm.HYPERCORE_INFO_URL,
    min_yield_stack_tvl_usd: float = 2_000_000.0,
) -> HyperEvmYieldInputs:
    """Fetch live HyperEVM LST/lending yields, real lendBorrow rates, HYPE perp funding, and Boros fixed HYPE rate."""
    now_ms = int(time.time() * 1000)
    perps, _ = evm.fetch_hypercore_markets(client, info_url=info_url)
    hype = perps.get("HYPE") or {}
    hype_px = _f(hype.get("mark_px"))
    hype_apr = _f(hype.get("funding_hourly")) * 8760.0 * 100.0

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
    except Exception:
        pass

    # Live DeFiLlama Hyperliquid L1 / HyperEVM pools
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
    hyperlend_usdc_pool_id = ""
    loop_stable_borrow_pool_ids: set[str] = set()
    limusd_borrow_pool_ids: set[str] = set()

    rl = client.get(defillama_url, timeout=25.0)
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
        if proj in EXCLUDED_PROTOCOLS or any(excl in proj for excl in ("resolv",)):
            continue
        sym = str(p.get("symbol") or "").upper()
        chain = str(p.get("chain") or "").lower()
        pool_id = str(p.get("pool") or "")
        tvl = _f(p.get("tvlUsd"))
        raw_apy = _f(p.get("apy"))
        mean30_apy = _f(p.get("apyMean30d"), 0.0)
        # Conservative 30d-mean smoothing prevents 1-day utilization/reward spikes (e.g. HyperLend 9.3%,
        # Morpho ROXLIM 11.5%, LHYPE 9.2%) from poisoning Tier-0 or Yield Stack hurdles.
        apy = min(raw_apy, mean30_apy) if mean30_apy > 0.0 else raw_apy
        if "hyperliquid" not in chain and "hyperevm" not in chain:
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
        elif proj == "morpho-blue" and "KHYPE" in sym and pool_id:
            # Morpho Blue kHYPE-collateralized stablecoin debt market
            loop_stable_borrow_pool_ids.add(pool_id)
        elif proj == "morpho-blue" and "LIMUSD" in sym and pool_id:
            limusd_borrow_pool_ids.add(pool_id)
        elif proj == "hyperlend-pooled" and sym == "KHYPE":
            # Collateral supply TVL only: do NOT treat kHYPE token borrow APR as stablecoin debt cost
            hyperlend_khype_tvl = max(hyperlend_khype_tvl, tvl)
        elif proj == "hyperlend-pooled" and any(s in sym for s in ("USDC", "USDT", "USDXL", "FEUSD")) and tvl > hyperlend_usdc_tvl:
            hyperlend_usdc_apy, hyperlend_usdc_tvl = apy, tvl
            hyperlend_usdc_pool_id = pool_id
            if pool_id:
                loop_stable_borrow_pool_ids.add(pool_id)
        elif proj == "felix-cdp" and sym == "WHYPE":
            felix_whype_tvl = max(felix_whype_tvl, tvl)
            if pool_id:
                loop_stable_borrow_pool_ids.add(pool_id)
        elif proj == "felix-cdp" and "KHYPE" in sym and pool_id:
            loop_stable_borrow_pool_ids.add(pool_id)
        elif proj in ("felix-cdp", "felix") and sym == "FEUSD" and tvl > felix_stab_tvl:
            # Separate Felix CDP FEUSD Stability Pool from pure USDC lending while preserving fallback
            felix_stab_apy, felix_stab_tvl = apy, tvl
            if pool_id:
                loop_stable_borrow_pool_ids.add(pool_id)
        elif proj in ("felix-cdp", "felix") and any(s in sym for s in ("USDC", "USDXL", "USDT")) and tvl > felix_usdc_tvl:
            felix_usdc_apy, felix_usdc_tvl = apy, tvl
            if pool_id:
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

    # Optional live DeFiLlama /lendBorrow lookup for real borrow APRs & pool utilization guards
    khype_borrow_apr = 0.0
    limusd_borrow_apr = 0.0
    hyperlend_usdc_util_pct = 0.0
    try:
        rlb = client.get(defillama_lend_borrow_url, timeout=20.0)
        if rlb.status_code == 200:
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
                    if pid in loop_stable_borrow_pool_ids and net_b > 0.0:
                        khype_borrow_apr = max(khype_borrow_apr, net_b)
                    if pid in limusd_borrow_pool_ids and net_b > 0.0:
                        limusd_borrow_apr = max(limusd_borrow_apr, net_b)
                    if pid == hyperlend_usdc_pool_id:
                        tot_sup = _f(row.get("totalSupplyUsd"), 0.0)
                        tot_bor = _f(row.get("totalBorrowUsd"), 0.0)
                        if tot_sup > 0.0 and tot_bor >= 0.0:
                            hyperlend_usdc_util_pct = min(100.0, max(0.0, (tot_bor / tot_sup) * 100.0))
    except Exception:
        pass
    hyperlend_util_gated = hyperlend_usdc_util_pct > HYPERLEND_MAX_SAFE_UTILIZATION_PCT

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
        limusd_borrow_apr_pct=round(limusd_borrow_apr, 2),
        hyperlend_usdc_utilization_pct=round(hyperlend_usdc_util_pct, 2),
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
    )


def run_hyperevm_yield_stack_scan(
    client: httpx.Client | None = None,
    *,
    perp_leverage: float = 2.0,
    loop_ltv: float = 0.50,
    assumed_stable_borrow_apr_pct: float = 3.5,
) -> HyperEvmYieldSnapshot:
    own = client is None
    c = client or httpx.Client(timeout=25.0)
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
