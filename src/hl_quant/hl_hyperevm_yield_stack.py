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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class YieldStackStrategyRow:
    name: str
    rate_type: str  # "Fixed (Boros)" | "Floating" | "Benchmark"
    gross_stacked_apr_pct: float  # on hedged notional
    capital_efficiency_pct: float  # % of total deposit deployed as hedged notional (e.g. 66.7% at 2x perp margin)
    net_deposit_apr_pct: float  # true net APR on total $ deposit after margin split & borrow cost
    spread_vs_hlp_pct: float
    perp_leverage: float
    liq_buffer_pct: float  # approximate % upward HYPE rally before short perp margin hits liquidation
    key_risks: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
    borrow_apr = max(float(assumed_stable_borrow_apr_pct), implied_borrow_apr)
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
    rows.append(
        YieldStackStrategyRow(
            name=f"Composable Loop: kHYPE -> Felix/HyperLend ({int(loop_ltv*100)}% LTV) -> Short HYPE",
            rate_type="Fixed (Boros)" if use_boros_loop else "Floating",
            gross_stacked_apr_pct=round(gross_loop, 2),
            capital_efficiency_pct=loop_cap_eff,
            net_deposit_apr_pct=round(net_loop, 2),
            spread_vs_hlp_pct=round(net_loop - inp.hlp_apr_pct, 2),
            perp_leverage=loop_lev,
            liq_buffer_pct=loop_liq_buf,
            key_risks="Двусторонний риск ликвидации (обвал HYPE на CDP + ралли HYPE на перпе), рост borrow rate",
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
            )
        )

    rows.sort(key=lambda r: (r.rate_type == "Benchmark", -r.net_deposit_apr_pct))
    return rows


def fetch_hyperevm_yield_inputs(
    client: httpx.Client,
    *,
    defillama_url: str = DEFILLAMA_POOLS_URL,
    info_url: str = evm.HYPERCORE_INFO_URL,
) -> HyperEvmYieldInputs:
    """Fetch live HyperEVM LST/lending yields, HYPE perp funding, and Boros fixed HYPE rate."""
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
    liminal_apy = hlp_apr = hlp_tvl = 0.0
    rl = client.get(defillama_url, timeout=25.0)
    if rl.status_code != 200:
        raise RuntimeError(f"DeFiLlama pools fetch failed with HTTP {rl.status_code}; refusing to emit zero yields")
    dl_payload = rl.json()
    dl_pools = (dl_payload or {}).get("data") if isinstance(dl_payload, dict) else None
    if not isinstance(dl_pools, list) or not dl_pools:
        raise RuntimeError("DeFiLlama pools payload is empty or malformed; refusing to emit zero yields")
    for p in dl_pools:
        proj = str(p.get("project") or "").lower()
        sym = str(p.get("symbol") or "").upper()
        chain = str(p.get("chain") or "").lower()
        tvl = _f(p.get("tvlUsd"))
        apy = _f(p.get("apy"))
        if "hyperliquid" not in chain and "hyperevm" not in chain:
            continue
        if proj == "kinetiq-khype" and sym == "KHYPE" and tvl >= khype_tvl:
            khype_apy, khype_tvl = apy, tvl
        elif proj == "sthype" and sym == "STHYPE" and tvl >= sthype_tvl:
            sthype_apy, sthype_tvl = apy, tvl
        elif proj == "morpho-blue" and "FEUSD" in sym and tvl > morpho_feusd_tvl:
            morpho_feusd_apy, morpho_feusd_tvl = apy, tvl
        elif proj == "hyperlend-pooled" and sym == "KHYPE":
            hyperlend_khype_tvl = max(hyperlend_khype_tvl, tvl)
        elif proj == "hyperlend-pooled" and any(s in sym for s in ("USDC", "USDT", "USDXL", "FEUSD")) and tvl > hyperlend_usdc_tvl:
            hyperlend_usdc_apy, hyperlend_usdc_tvl = apy, tvl
        elif proj == "felix-cdp" and sym == "WHYPE":
            felix_whype_tvl = max(felix_whype_tvl, tvl)
        elif proj in ("felix-cdp", "felix") and any(s in sym for s in ("USDC", "FEUSD", "USDXL", "USDT")) and tvl > felix_usdc_tvl:
            felix_usdc_apy, felix_usdc_tvl = apy, tvl
        elif proj == "liminal-basis" and "HYPE" in sym:
            liminal_apy = max(liminal_apy, apy)
        elif proj == "hyperliquid-hlp" and tvl >= hlp_tvl:
            hlp_apr, hlp_tvl = apy, tvl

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
