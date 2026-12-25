"""HyperEVM (Chain 999) on-chain DeFi & HyperCore cross-layer intelligence scanner (v2).

100% read-only analytics combining:
1. **HyperEVM JSON-RPC** (``https://rpc.hyperliquid.xyz/evm``): block height, gas price,
   and direct ABI ``eth_call`` reads of live Uniswap-V3-style concentrated-liquidity pools
   on **HyperSwap V3** and **Project X (PRJX V3)** (``slot0``, ``liquidity``, ``token0``,
   ``token1``, ``decimals``) with zero external Web3 dependencies.
2. **True Peg-Adjusted HyperCore ↔ HyperEVM Arbitrage + V3 Depth Slippage**:
   - Reads live on-chain ``USDC/USDT0 1bp`` stable pools so USDT0-quoted pools are normalized
     into true USDC terms (eliminating false stablecoin-peg arb signals!).
   - Computes exact concentrated-liquidity active-tick virtual depth (USD) and average price
     impact (bps) for ``$5k``, ``$25k``, and ``$100k`` clip sizes from ``L`` and ``sqrtPriceX96``.
3. **HyperEVM Native ``L1Read`` Precompiles** (``0x000...0806..0809``):
   - Reads HyperCore ``markPx``, ``oraclePx``, and ``l1BlockNumber`` directly from inside
     HyperEVM via ``eth_call`` and verifies on-chain vs REST consensus.
4. **HyperCore Spot ↔ Perp Cash-and-Carry Basis** & **HLP / Liquidator Vault Intelligence**
   & **Extreme-Funding Dislocation Detector**.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import html
import math
import os
import time
from typing import Any
from urllib.parse import urlparse

import httpx
from hl_quant.common.http import make_client

from hl_quant.common.num import as_float, combine_leg_slippage_bps as _combine_leg_slippage_bps
from hl_quant.common.degradation import note_degraded

HYPEREVM_RPC_URL = "https://rpc.hyperliquid.xyz/evm"
DEFAULT_HYPEREVM_RPC_CANDIDATES: tuple[str, ...] = (
    "https://rpc.hyperliquid.xyz/evm",
    "https://rpc.hyperlend.finance",
    "https://hyperliquid.drpc.org",
    "https://rpc.hypurrscan.io",
)
DEFAULT_MAX_SPOT_ARB_RPC_LATENCY_MS = 100.0
DEFAULT_MAX_OBSERVATION_RPC_LATENCY_MS = 500.0
DEFAULT_RPC_PROBE_TIMEOUT_S = 1.5
DEFAULT_RPC_TIMEOUT_S = 5.0
HYPERCORE_INFO_URL = "https://api.hyperliquid.xyz/info"
HLP_VAULT_ADDRESS = "0xdfc24b077bc1425ad1dea75bcb6f8158e10df303"

# Standard EVM function selectors
SEL_SLOT0 = "0x3850c7bd"
SEL_GLOBAL_STATE = "0xe76c01e4"  # Algebra V3 (Nest) globalState() -> (sqrtPriceX96, ...)
SEL_LIQUIDITY = "0x1a686502"
SEL_TOKEN0 = "0x0dfe1681"
SEL_TOKEN1 = "0xd21220a7"
SEL_DECIMALS = "0x313ce567"
SEL_BALANCE_OF = "0x70a08231"
# Fallback only: the "structural" USDT0 discount is the global USDC/USDT cross rate (Binance 90d median
# ~ -8.7 bps, range -23..+6 bps), not a Hyperliquid constant. Live value: ``fetch_cex_usdc_usdt_equilibrium_bps``.
DEFAULT_USDT0_EQUILIBRIUM_DISCOUNT_BPS = 10.0
BINANCE_USDCUSDT_BOOK_URL = "https://api.binance.com/api/v3/ticker/bookTicker?symbol=USDCUSDT"
BYBIT_USDCUSDT_TICKER_URL = "https://api.bybit.com/v5/market/tickers?category=spot&symbol=USDCUSDT"
MAX_ABS_USDC_USDT_EQUILIBRIUM_BPS = 100.0

# HyperEVM native L1Read precompile addresses (Chain 999)
PRECOMPILE_MARK_PX = "0x0000000000000000000000000000000000000806"
PRECOMPILE_ORACLE_PX = "0x0000000000000000000000000000000000000807"
PRECOMPILE_SPOT_PX = "0x0000000000000000000000000000000000000808"
PRECOMPILE_L1_BLOCK = "0x0000000000000000000000000000000000000809"

# Verified HyperEVM (Chain 999) canonical tokens
HYPEREVM_TOKENS: dict[str, tuple[str, int]] = {
    "WHYPE": ("0x5555555555555555555555555555555555555555", 18),
    "USDC": ("0xb88339cb7199b77e23db6e890353e22632ba630f", 6),
    "USDT0": ("0xb8ce59fc3717ada4c02eadf9682a9e934f625ebb", 6),
    "UBTC": ("0x9fdbda0a5e284c32744d2f17ee5c74b284993463", 8),
    "UETH": ("0xbe6727b535545c67d5caa73dea54865b92cf7907", 18),
    "USOL": ("0x068f321fa8fb9f0d135f290ef6a3e2813e1c8a29", 9),
}

# Verified live USDC/USDT0 1bp stable pools on HyperEVM for exact peg normalization
STABLE_PEG_POOLS: tuple[tuple[str, str, float], ...] = (
    ("PRJX V3 USDC/USDT0 1bp", "0x94291bea4c3ac9dbe81615083bb9a028722eebec", 1.0),
    ("HyperSwap V3 USDC/USDT0 1bp", "0x55443b2a8ee28dc35172d9e7d8982b4282415356", 1.0),
)

# Verified liquid HyperEVM LST/WHYPE pools for Zero-Silo Opportunistic Depeg Overlay (>= $500k real TVL)
# Tuple: (label, pool_address, base_symbol, quote_symbol, fee_bps, is_algebra)
LST_DEPEG_POOLS: tuple[tuple[str, str, str, str, float, bool], ...] = (
    ("Nest Algebra kHYPE/WHYPE 1bp", "0xa83d60b1a9ca6dd1d0d2d9275c700114f2f3a8d6", "kHYPE", "WHYPE", 1.0, True),
    ("PRJX V3 kHYPE/WHYPE 1bp", "0xbe352daf66af94ccf2012a154a67daef95facb91", "kHYPE", "WHYPE", 1.0, False),
)

# Canonical HyperCore spot token -> perp coin mapping (Unit-bridged U-prefix assets)
SPOT_TO_PERP_ALIAS: dict[str, str] = {
    "HYPE": "HYPE",
    "UBTC": "BTC",
    "UETH": "ETH",
    "USOL": "SOL",
    "UPUMP": "PUMP",
    "UZEC": "ZEC",
    "UFART": "FARTCOIN",
    "PURR": "PURR",
    "HXMR": "XMR",
}


@dataclass(frozen=True, slots=True)
class PoolSpec:
    dex: str
    label: str
    pool_address: str
    base_symbol: str  # e.g. "WHYPE", "UBTC", "UETH"
    quote_symbol: str  # e.g. "USDC", "USDT0", "WHYPE"
    core_base_perp: str  # e.g. "HYPE", "BTC", "ETH"
    core_quote_perp: str | None  # None when quote is USD stablecoin; "HYPE" when quoted in WHYPE
    fee_bps: float  # pool swap fee in bps (e.g. 5.0 for 0.05%, 30.0 for 0.30%)


DEFAULT_HYPEREVM_POOLS: tuple[PoolSpec, ...] = (
    PoolSpec("PRJX V3", "WHYPE/USDC 5bp", "0x6c9a33e3b592c0d65b3ba59355d5be0d38259285", "WHYPE", "USDC", "HYPE", None, 5.0),
    PoolSpec("PRJX V3", "WHYPE/USDT0 5bp", "0xbd19e19e4b70eb7f248695a42208bc1edbbfb57d", "WHYPE", "USDT0", "HYPE", None, 5.0),
    PoolSpec("HyperSwap V3", "WHYPE/USDT0 5bp", "0x337b56d87a6185cd46af3ac2cdf03cbc37070c30", "WHYPE", "USDT0", "HYPE", None, 5.0),
    PoolSpec("HyperSwap V3", "WHYPE/USDC 30bp", "0xe712d505572b3f84c1b4deb99e1beab9dd0e23c9", "WHYPE", "USDC", "HYPE", None, 30.0),
    PoolSpec("PRJX V3", "UBTC/USDT0 5bp", "0xfd0cb41a4a28b5ca13affe65cd5924f461b3c850", "UBTC", "USDT0", "BTC", None, 5.0),
    PoolSpec("PRJX V3", "UBTC/WHYPE 30bp", "0x0d6ecb912b6ee160e95bc198b618acc1bcb92525", "UBTC", "WHYPE", "BTC", "HYPE", 30.0),
    PoolSpec("HyperSwap V3", "UBTC/WHYPE 30bp", "0x3a36b04bcc1d5e2e303981ef643d2668e00b43e7", "UBTC", "WHYPE", "BTC", "HYPE", 30.0),
    PoolSpec("PRJX V3", "UETH/WHYPE 30bp", "0xaf80230eb13222db743c21762f65a046bb5f5437", "UETH", "WHYPE", "ETH", "HYPE", 30.0),
    PoolSpec("HyperSwap V3", "UETH/WHYPE 30bp", "0x719d7f4388cb0efb6a48f3c3266e443edce6588a", "UETH", "WHYPE", "ETH", "HYPE", 30.0),
    PoolSpec("PRJX V3", "UETH/USDT0 30bp", "0xaeae69783e3121196a45f3930fa141f462a4df2f", "UETH", "USDT0", "ETH", None, 30.0),
)


def fetch_cex_usdc_usdt_equilibrium_bps(
    client: httpx.Client,
    *,
    timeout_s: float = 5.0,
    fallback_bps: float = DEFAULT_USDT0_EQUILIBRIUM_DISCOUNT_BPS,
) -> tuple[float, str]:
    """Return the live global ``USDT per 1 USDC`` premium in bps (same sign as ``usdt0_peg_discount_bps``).

    Order: Binance ``USDCUSDT`` book mid -> Bybit spot ``USDCUSDT`` bid/ask mid -> ``fallback_bps``.
    Any transport/parse error or an implausible value (``|bps| > 100``) falls through to the next source.
    """

    def _mid_bps(bid: object, ask: object) -> float | None:
        try:
            b, a = float(bid), float(ask)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(b) and math.isfinite(a)) or b <= 0.0 or a <= 0.0 or a < b:
            return None
        bps = ((b + a) / 2.0 - 1.0) * 1e4
        return bps if abs(bps) <= MAX_ABS_USDC_USDT_EQUILIBRIUM_BPS else None

    try:
        resp = client.get(BINANCE_USDCUSDT_BOOK_URL, timeout=timeout_s)
        resp.raise_for_status()
        body = resp.json()
        bps = _mid_bps(body.get("bidPrice"), body.get("askPrice")) if isinstance(body, dict) else None
        if bps is not None:
            return round(bps, 3), "binance_usdcusdt"
    except Exception as exc:
        note_degraded(__name__, "cex_peg.binance_usdcusdt", exc)
    try:
        resp = client.get(BYBIT_USDCUSDT_TICKER_URL, timeout=timeout_s)
        resp.raise_for_status()
        rows = ((resp.json() or {}).get("result") or {}).get("list") or []
        row = rows[0] if rows and isinstance(rows[0], dict) else {}
        bps = _mid_bps(row.get("bid1Price"), row.get("ask1Price"))
        if bps is not None:
            return round(bps, 3), "bybit_usdcusdt"
    except Exception as exc:
        note_degraded(__name__, "cex_peg.bybit_usdcusdt", exc)
    return float(fallback_bps), "fallback_constant"


def apply_usdt0_equilibrium(chain: "HyperEVMChainHealth", equilibrium_bps: float, source: str) -> "HyperEVMChainHealth":
    """Re-derive USDT0 dislocation vs a live USDC/USDT equilibrium instead of the static constant.

    When the on-chain peg itself is a placeholder (``stable_peg_source`` starting with ``fallback``,
    i.e. every stable-pool read failed) there is no observed price, so the dislocation is never
    marked actionable no matter how far the CEX equilibrium sits from 1.0.
    """
    disloc = round(chain.usdt0_peg_discount_bps - float(equilibrium_bps), 2)
    peg_observed = not str(chain.stable_peg_source or "").startswith("fallback")
    return replace(
        chain,
        usdt0_equilibrium_discount_bps=round(float(equilibrium_bps), 3),
        usdt0_equilibrium_source=source,
        usdt0_dislocation_bps=disloc,
        usdt0_dislocation_actionable=bool(peg_observed and abs(disloc) >= 15.0),
    )


@dataclass(frozen=True, slots=True)
class HyperEVMChainHealth:
    chain_id: int
    block_number: int
    gas_price_gwei: float
    rpc_latency_ms: float
    l1_block_number: int = 0
    usdt0_per_usdc: float = 1.0
    usdt0_peg_discount_bps: float = 0.0
    stable_peg_source: str = ""
    usdt0_discount_actionable: bool = False
    usdt0_equilibrium_discount_bps: float = DEFAULT_USDT0_EQUILIBRIUM_DISCOUNT_BPS
    usdt0_dislocation_bps: float = 0.0
    usdt0_dislocation_actionable: bool = False
    usdt0_equilibrium_source: str = "fallback_constant"


@dataclass(frozen=True, slots=True)
class L1ReadOracleRow:
    coin: str
    asset_index: int
    l1read_mark_px: float
    l1read_oracle_px: float
    rest_mark_px: float
    drift_bps: float


@dataclass(frozen=True, slots=True)
class EvmPoolArbOpportunity:
    dex: str
    label: str
    pool_address: str
    evm_price: float
    core_ref_price: float
    gross_spread_bps: float  # raw (evm - core) / core * 1e4
    peg_adjusted_spread_bps: float  # after normalizing USDT0 -> USDC via on-chain 1bp pool
    pool_fee_bps: float
    core_fee_bps: float
    stable_leg_fee_bps: float
    net_arb_bps: float  # |peg_adjusted_spread_bps| - pool_fee - core_fee - stable_leg_fee
    direction: str
    active_liquidity_raw: int
    virtual_depth_usd: float
    slippage_5k_bps: float
    slippage_25k_bps: float
    slippage_100k_bps: float
    net_arb_25k_bps: float  # net_arb_bps - slippage_25k_bps
    executable: bool
    execution_blocked_reason: str | None = None


@dataclass(frozen=True, slots=True)
class SpotPerpBasisRow:
    spot_token: str
    perp_coin: str
    spot_mid: float
    perp_mark: float
    basis_bps: float
    funding_hourly_bps: float
    funding_apr_pct: float
    spot_day_vol_usd: float
    perp_oi_usd: float
    strategy_hint: str
    est_reverse_carry_net_apr_pct: float | None = None


@dataclass(frozen=True, slots=True)
class VaultIntelRow:
    name: str
    address: str
    tvl_usd: float
    apr_pct: float
    open_positions_count: int
    total_notional_usd: float
    margin_utilization_pct: float


@dataclass(frozen=True, slots=True)
class FundingExtremumRow:
    coin: str
    mark_px: float
    funding_hourly_bps: float
    funding_apr_pct: float
    open_interest_usd: float
    day_vol_usd: float
    premium_bps: float


@dataclass(frozen=True, slots=True)
class StablePegSweepOpportunity:
    """Latency-insensitive stablecoin peg-sweep opportunity (e.g. ``USDC -> USDT0`` 1bp pools)."""

    pool_label: str
    pool_address: str
    usdt0_per_usdc: float
    peg_discount_bps: float
    pool_fee_bps: float
    net_peg_arb_bps: float
    direction: str
    active_liquidity_raw: int
    virtual_depth_usd: float
    slippage_5k_bps: float
    slippage_25k_bps: float
    slippage_100k_bps: float
    net_peg_arb_25k_bps: float
    executable: bool
    onchain_tvl_usd: float | None = None
    equilibrium_dislocation_bps: float = 0.0
    dislocation_executable: bool = False
    # Swap direction / slippage for the equilibrium-relative dislocation trade, which can be the
    # opposite of the absolute-peg ``direction`` once the live USDC/USDT equilibrium is signed.
    equilibrium_direction: str = ""
    equilibrium_slippage_5k_bps: float = 0.0
    equilibrium_slippage_25k_bps: float = 0.0


@dataclass(frozen=True, slots=True)
class LstDepegOpportunity:
    """Zero-Silo Opportunistic LST/WHYPE depeg overlay quote (Nest Algebra + PRJX V3)."""

    pool_label: str
    pool_address: str
    base_symbol: str
    quote_symbol: str
    pool_price_in_quote: float
    nav_anchor_price: float
    nav_discount_bps: float  # positive => LST trading cheap vs NAV anchor
    pool_fee_bps: float
    onchain_tvl_usd: float
    virtual_depth_usd: float
    slippage_25k_bps: float
    slippage_50k_bps: float
    dex_reversion_actionable: bool  # >= 25 bps discount, TVL >= $500k, slip_25k <= 5 bps
    unstake_hedge_actionable: bool  # >= 50 bps discount, TVL >= $500k, slip_25k <= 5 bps


@dataclass(frozen=True, slots=True)
class HyperEVMDefiSnapshot:
    observed_at_ms: int
    chain: HyperEVMChainHealth
    l1_read_oracles: list[L1ReadOracleRow]
    evm_arb: list[EvmPoolArbOpportunity]
    spot_perp_basis: list[SpotPerpBasisRow]
    vaults: list[VaultIntelRow]
    extreme_funding: list[FundingExtremumRow]
    spot_arb_skipped_reason: str | None = None
    stable_peg_arb: list[StablePegSweepOpportunity] = field(default_factory=list)
    lst_depeg_arb: list[LstDepegOpportunity] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "observed_at_ms": self.observed_at_ms,
            "chain": asdict(self.chain),
            "l1_read_oracles": [asdict(x) for x in self.l1_read_oracles],
            "evm_arb": [asdict(x) for x in self.evm_arb],
            "spot_perp_basis": [asdict(x) for x in self.spot_perp_basis],
            "vaults": [asdict(x) for x in self.vaults],
            "extreme_funding": [asdict(x) for x in self.extreme_funding],
            "spot_arb_skipped_reason": self.spot_arb_skipped_reason,
            "stable_peg_arb": [asdict(x) for x in self.stable_peg_arb],
            "lst_depeg_arb": [asdict(x) for x in self.lst_depeg_arb],
        }


# --------------------------------------------------------------------------- Pure EVM ABI & V3 Depth math


def decode_v3_price_from_sqrt_x96(
    sqrt_price_x96: int,
    *,
    dec0: int,
    dec1: int,
    invert: bool = False,
) -> float:
    """Decode human-readable spot price from Uniswap V3 ``sqrtPriceX96``."""
    if sqrt_price_x96 <= 0:
        return 0.0
    ratio = float(sqrt_price_x96) / float(1 << 96)
    p_1_per_0 = (ratio * ratio) * (10.0 ** (int(dec0) - int(dec1)))
    if p_1_per_0 <= 0 or not math.isfinite(p_1_per_0):
        return 0.0
    return (1.0 / p_1_per_0) if invert else p_1_per_0


def compute_v3_virtual_depth_and_slippage(
    liquidity_raw: int,
    sqrt_price_x96: int,
    *,
    dec0: int,
    token0_usd: float,
    clips_usd: tuple[float, ...] = (5_000.0, 25_000.0, 100_000.0),
    side: str = "sell",
    tick_spacing_bps: float | None = None,
) -> tuple[float, dict[float, float]]:
    """Compute concentrated-liquidity active-tick virtual depth (USD) and exact average slippage (bps).

    In Uniswap V3, virtual token0 reserve inside the active tick is ``x_virt = L / sqrtP``
    (in raw units), so one-side virtual USD depth is ``V_virt = (L / sqrtP) / 10^dec0 * p0_usd``.
    Under constant-product virtual reserves ``x_virt * y_virt = L^2``, the exact in-tick average
    execution price impact for a clip of ``dV`` USD of token0 (valued at the initial mid) is:

    - ``side="sell"`` (token0 into the pool): ``dV / (V_virt + dV) * 1e4`` bps;
    - ``side="buy"`` (token0 out of the pool): ``dV / (V_virt - dV) * 1e4`` bps, capped at 9999 when
      ``dV >= V_virt`` (the clip would drain the active tick's virtual reserve).

    When ``tick_spacing_bps`` is provided (live ``slot0`` reads without multi-tick bitmap walking),
    only ``~0.5 * V_virt * (tick_spacing_bps / 1e4)`` of real reserve is guaranteed inside the active
    tick; clips exceeding that real tick capacity incur a conservative liquidity-cliff penalty so single
    narrow LP ranges cannot fake multi-$100k depth.
    """
    if side not in ("sell", "buy"):
        raise ValueError(f"side must be 'sell' or 'buy', got {side!r}")
    if liquidity_raw <= 0 or sqrt_price_x96 <= 0 or token0_usd <= 0:
        return 0.0, {c: 9999.0 for c in clips_usd}
    sqrt_p = float(sqrt_price_x96) / float(1 << 96)
    if sqrt_p <= 0:
        return 0.0, {c: 9999.0 for c in clips_usd}
    x_virt_human = (float(liquidity_raw) / sqrt_p) / (10.0 ** int(dec0))
    v_depth_usd = x_virt_human * token0_usd
    if v_depth_usd <= 0 or not math.isfinite(v_depth_usd):
        return 0.0, {c: 9999.0 for c in clips_usd}

    real_tick_usd: float | None = None
    if tick_spacing_bps is not None and tick_spacing_bps > 0:
        # Half-tick real capacity assuming symmetric position around current price inside [tickLower, tickUpper]
        real_tick_usd = max(1.0, 0.5 * v_depth_usd * (float(tick_spacing_bps) / 1e4))

    def _impact_bps(clip: float) -> float:
        if side == "sell":
            base_imp = (clip / (v_depth_usd + clip)) * 1e4
        elif clip >= v_depth_usd:
            return 9999.0
        else:
            base_imp = (clip / (v_depth_usd - clip)) * 1e4
        if real_tick_usd is not None and clip > real_tick_usd:
            # Beyond the guaranteed active-tick reserve, liquidity may drop sharply across unquoted ticks
            overflow_ratio = (clip - real_tick_usd) / real_tick_usd
            cliff_bps = float(tick_spacing_bps or 0.0) * min(overflow_ratio, 500.0)
            base_imp += cliff_bps
        return min(max(base_imp, 0.0), 9999.0)

    impacts = {c: round(_impact_bps(c), 2) for c in clips_usd}
    return round(v_depth_usd, 2), impacts


def _validate_rpc_url(url: str) -> str:
    cleaned = str(url or "").strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        raise ValueError(f"Invalid HyperEVM RPC URL: {url!r}")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"HyperEVM RPC URL must use http(s):// with a valid host: {url!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("HyperEVM RPC URL must not contain embedded userinfo credentials")
    return cleaned


def default_hyperevm_rpc_url() -> str:
    raw = os.getenv("HL_HYPEREVM_RPC_URL", "").strip()
    return _validate_rpc_url(raw or HYPEREVM_RPC_URL)


DEFAULT_RPC_MAX_BATCH_SIZE = 20


def _is_live_http_client(client: httpx.Client) -> bool:
    """Return True only for real network ``httpx.Client`` instances (not ``MockTransport``/fakes)."""
    return isinstance(getattr(client, "_transport", None), httpx.HTTPTransport)


def rpc_call(
    client: httpx.Client,
    method: str,
    params: list[Any],
    *,
    rpc_url: str = HYPEREVM_RPC_URL,
    timeout: float | None = None,
) -> Any:
    rpc_url = _validate_rpc_url(rpc_url)
    kwargs: dict[str, Any] = {"json": {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}}
    if timeout is not None:
        kwargs["timeout"] = float(timeout)
    resp = client.post(rpc_url, **kwargs)
    resp.raise_for_status()
    payload = resp.json() or {}
    if "error" in payload and payload["error"]:
        raise RuntimeError(f"HyperEVM RPC error ({method}): {payload['error']}")
    return payload.get("result")


_DEFAULT_RPC_CALL = rpc_call


def rpc_batch_call(
    client: httpx.Client,
    calls: Sequence[tuple[str, list[Any]]],
    *,
    rpc_url: str = HYPEREVM_RPC_URL,
    timeout: float | None = None,
    max_batch_size: int = DEFAULT_RPC_MAX_BATCH_SIZE,
    allow_item_errors: bool = False,
) -> list[Any]:
    """Execute JSON-RPC 2.0 array batches in minimal HTTP round-trips with safe per-call fallback.

    Maps responses back by ``"id"`` regardless of server reply order. If the RPC endpoint rejects
    JSON-RPC batching, returns a non-list / malformed payload, or ``rpc_call`` is monkeypatched
    in tests, transparently falls back to individual ``rpc_call`` requests.
    """
    rpc_url = _validate_rpc_url(rpc_url)
    call_list = list(calls)
    if not call_list:
        return []

    def _fallback_sequential(chunk: Sequence[tuple[str, list[Any]]]) -> list[Any]:
        out: list[Any] = []
        for method, params in chunk:
            try:
                out.append(rpc_call(client, method, params, rpc_url=rpc_url, timeout=timeout))
            except Exception:
                if not allow_item_errors:
                    raise
                out.append(None)
        return out

    if rpc_call is not _DEFAULT_RPC_CALL:
        return _fallback_sequential(call_list)

    step = max(1, int(max_batch_size))
    results: list[Any] = []
    for start in range(0, len(call_list), step):
        chunk = call_list[start : start + step]
        batch_payload = [
            {"jsonrpc": "2.0", "id": idx, "method": method, "params": params}
            for idx, (method, params) in enumerate(chunk)
        ]
        kwargs: dict[str, Any] = {"json": batch_payload}
        if timeout is not None:
            kwargs["timeout"] = float(timeout)
        try:
            resp = client.post(rpc_url, **kwargs)
            resp.raise_for_status()
            payload = resp.json()
        except Exception:
            results.extend(_fallback_sequential(chunk))
            continue

        if not isinstance(payload, list) or len(payload) != len(chunk):
            results.extend(_fallback_sequential(chunk))
            continue

        by_id: dict[int, dict[str, Any]] = {}
        valid = True
        for item in payload:
            if not isinstance(item, dict) or "id" not in item:
                valid = False
                break
            item_id = item.get("id")
            if isinstance(item_id, bool) or not isinstance(item_id, int) or not (0 <= item_id < len(chunk)) or item_id in by_id:
                valid = False
                break
            by_id[item_id] = item

        if not valid or len(by_id) != len(chunk):
            results.extend(_fallback_sequential(chunk))
            continue

        # Some public RPCs return -32600 Invalid Request for every item when batching is disabled.
        if all(
            isinstance(by_id[i].get("error"), dict) and by_id[i]["error"].get("code") == -32600
            for i in range(len(chunk))
        ):
            results.extend(_fallback_sequential(chunk))
            continue

        for idx in range(len(chunk)):
            item = by_id[idx]
            if "error" in item and item["error"]:
                if allow_item_errors:
                    results.append(None)
                else:
                    raise RuntimeError(f"HyperEVM RPC error ({chunk[idx][0]}): {item['error']}")
            else:
                results.append(item.get("result"))
    return results


def _parse_rpc_urls(raw: Iterable[str] | str | None, primary_url: str) -> list[str]:
    """Build deduplicated list of valid HTTP(S) RPC URLs, always including ``primary_url``."""
    items = raw.split(",") if isinstance(raw, str) else list(raw or ())
    urls: list[str] = []
    seen: set[str] = set()
    for candidate in [*items, primary_url]:
        raw_url = str(candidate).strip()
        if not raw_url:
            continue
        url = _validate_rpc_url(raw_url)
        if url not in seen:
            seen.add(url)
            urls.append(url)
    return urls


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
    except ValueError:
        return default
    return val if math.isfinite(val) and val > 0.0 else default


def resolve_hyperevm_rpc_url(
    client: httpx.Client,
    primary_url: str = HYPEREVM_RPC_URL,
    candidate_urls: Iterable[str] | str | None = None,
    *,
    probe_timeout_s: float = DEFAULT_RPC_PROBE_TIMEOUT_S,
    parallel: bool = False,
) -> tuple[str, float]:
    """Probe ``eth_blockNumber`` across unique RPC URLs and return ``(best_url, best_latency_ms)``.

    When ``candidate_urls`` is ``None``, reads comma-separated ``HL_HYPEREVM_RPC_URLS`` from the
    environment and races them alongside ``primary_url``.
    """
    eff_primary = _validate_rpc_url(primary_url)
    eff_timeout = max(0.1, float(probe_timeout_s)) if math.isfinite(probe_timeout_s) else DEFAULT_RPC_PROBE_TIMEOUT_S
    raw_candidates = os.getenv("HL_HYPEREVM_RPC_URLS", "") if candidate_urls is None else candidate_urls
    urls = _parse_rpc_urls(raw_candidates, eff_primary)

    def _probe_one(url: str) -> tuple[str, float] | None:
        t0 = time.perf_counter()
        try:
            block_hex = rpc_call(client, "eth_blockNumber", [], rpc_url=url, timeout=eff_timeout)
            if not block_hex:
                return None
            int(str(block_hex), 16)
        except Exception:  # noqa: BLE001
            return None
        return url, round((time.perf_counter() - t0) * 1000.0, 1)

    if parallel and len(urls) > 1 and rpc_call is _DEFAULT_RPC_CALL:
        with ThreadPoolExecutor(max_workers=min(6, len(urls))) as pool:
            probes = list(pool.map(_probe_one, urls))
    else:
        probes = [_probe_one(url) for url in urls]

    best_url = eff_primary
    best_latency_ms = float("inf")
    for res in probes:
        if res is None:
            continue
        url, latency_ms = res
        if latency_ms < best_latency_ms:
            best_latency_ms = latency_ms
            best_url = url
    return best_url, best_latency_ms


def eth_call(client: httpx.Client, to: str, data: str, *, rpc_url: str = HYPEREVM_RPC_URL) -> str:
    res = rpc_call(client, "eth_call", [{"to": to, "data": data}, "latest"], rpc_url=rpc_url)
    return str(res or "0x")


_DEFAULT_ETH_CALL = eth_call


def _eth_batch_call(
    client: httpx.Client,
    calls: Sequence[tuple[str, str]],
    *,
    rpc_url: str = HYPEREVM_RPC_URL,
    allow_item_errors: bool = True,
) -> list[str]:
    """Batch multiple ``eth_call`` reads in one JSON-RPC batch while honoring monkeypatched ``eth_call``."""
    if not calls:
        return []
    if eth_call is not _DEFAULT_ETH_CALL:
        out: list[str] = []
        for to, data in calls:
            try:
                out.append(str(eth_call(client, to, data, rpc_url=rpc_url) or "0x"))
            except Exception:
                if not allow_item_errors:
                    raise
                out.append("0x")
        return out
    rpc_calls = [("eth_call", [{"to": to, "data": data}, "latest"]) for to, data in calls]
    raw_results = rpc_batch_call(client, rpc_calls, rpc_url=rpc_url, allow_item_errors=allow_item_errors)
    return [str(res or "0x") for res in raw_results]


def _token0_is_usdc(token0_hex: str | None) -> bool:
    """Token order of a USDC/USDT0 pool. An RPC error of this one item reads as ``0x``: the price has no direction then."""
    token0 = "0x" + str(token0_hex or "")[-40:].lower()
    usdc, usdt0 = (HYPEREVM_TOKENS[symbol][0].lower() for symbol in ("USDC", "USDT0"))
    if token0 not in (usdc, usdt0):
        raise ValueError("token0 of a stable pool was not read")
    return token0 == usdc


def fetch_stable_peg_usdt0_per_usdc(
    client: httpx.Client,
    *,
    rpc_url: str = HYPEREVM_RPC_URL,
    include_dislocated: bool = False,
) -> tuple[float, float, str]:
    """Read live on-chain ``USDT0 per 1 USDC`` rate from HyperEVM 1bp stable pools."""
    if not STABLE_PEG_POOLS:
        return 1.0, 1.0, "fallback_1.0"
    eth_calls = [(addr, sel) for _name, addr, _fee in STABLE_PEG_POOLS for sel in (SEL_SLOT0, SEL_LIQUIDITY, SEL_TOKEN0)]
    try:
        raw_hexes = _eth_batch_call(client, eth_calls, rpc_url=rpc_url, allow_item_errors=True)
    except Exception:
        return 1.0, 1.0, "fallback_1.0"

    for idx, (name, _pool_addr, fee_bps) in enumerate(STABLE_PEG_POOLS):
        try:
            s0, liq_h, t0_h = raw_hexes[idx * 3 : idx * 3 + 3]
            if not s0 or len(s0) < 66 or int(liq_h or "0x0", 16) <= 0:
                continue
            px = decode_v3_price_from_sqrt_x96(int(s0[2:66], 16), dec0=6, dec1=6, invert=not _token0_is_usdc(t0_h))
            if 0.95 <= px <= 1.05 or (include_dislocated and px > 0):
                return px, fee_bps, name
        except Exception as exc:
            note_degraded(__name__, "stable_peg.pool_quote", exc)
    return 1.0, 1.0, "fallback_1.0"


def fetch_hyperevm_chain_health(client: httpx.Client, *, rpc_url: str = HYPEREVM_RPC_URL) -> HyperEVMChainHealth:
    t0 = time.perf_counter()
    block_hex = rpc_call(client, "eth_blockNumber", [], rpc_url=rpc_url)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    l1_block = 0
    if eth_call is _DEFAULT_ETH_CALL:
        chain_hex, gas_hex, l1_raw = rpc_batch_call(
            client,
            [
                ("eth_chainId", []),
                ("eth_gasPrice", []),
                ("eth_call", [{"to": PRECOMPILE_L1_BLOCK, "data": "0x"}, "latest"]),
            ],
            rpc_url=rpc_url,
            allow_item_errors=True,
        )
        if not chain_hex:
            chain_hex = rpc_call(client, "eth_chainId", [], rpc_url=rpc_url)
        if not gas_hex:
            gas_hex = rpc_call(client, "eth_gasPrice", [], rpc_url=rpc_url)
        try:
            l1_h = str(l1_raw or "0x")
            if l1_h and l1_h != "0x":
                l1_block = int(l1_h, 16)
        except Exception:
            l1_block = 0
    else:
        chain_hex = rpc_call(client, "eth_chainId", [], rpc_url=rpc_url)
        gas_hex = rpc_call(client, "eth_gasPrice", [], rpc_url=rpc_url)
        try:
            l1_h = eth_call(client, PRECOMPILE_L1_BLOCK, "0x", rpc_url=rpc_url)
            if l1_h and l1_h != "0x":
                l1_block = int(l1_h, 16)
        except Exception:
            l1_block = 0

    usdt0_per_usdc, _, peg_src = fetch_stable_peg_usdt0_per_usdc(client, rpc_url=rpc_url)
    peg_observed = not str(peg_src or "").startswith("fallback")
    peg_disc_bps = round((usdt0_per_usdc - 1.0) * 1e4, 2)
    eq_disc_bps = float(DEFAULT_USDT0_EQUILIBRIUM_DISCOUNT_BPS)
    disloc_bps = round(peg_disc_bps - eq_disc_bps, 2)

    return HyperEVMChainHealth(
        chain_id=int(str(chain_hex), 16),
        block_number=int(str(block_hex), 16),
        gas_price_gwei=round(int(str(gas_hex), 16) / 1e9, 4),
        rpc_latency_ms=round(dt_ms, 1),
        l1_block_number=l1_block,
        usdt0_per_usdc=round(usdt0_per_usdc, 6),
        usdt0_peg_discount_bps=peg_disc_bps,
        stable_peg_source=peg_src,
        usdt0_discount_actionable=bool(peg_observed and peg_disc_bps >= 5.0),
        usdt0_equilibrium_discount_bps=eq_disc_bps,
        usdt0_dislocation_bps=disloc_bps,
        usdt0_dislocation_actionable=bool(peg_observed and abs(disloc_bps) >= 15.0),
    )


def fetch_hyperevm_l1_read_precompiles(
    client: httpx.Client,
    perps: dict[str, dict[str, Any]],
    *,
    coins: tuple[str, ...] = ("BTC", "ETH", "SOL", "HYPE"),
    rpc_url: str = HYPEREVM_RPC_URL,
) -> list[L1ReadOracleRow]:
    """Read HyperCore ``markPx`` (0x0806) & ``oraclePx`` (0x0807) directly via HyperEVM L1Read precompiles."""
    eligible: list[tuple[str, dict[str, Any], int, float]] = []
    eth_calls: list[tuple[str, str]] = []
    for coin in coins:
        p = perps.get(coin)
        if not p or "asset_index" not in p:
            continue
        idx = int(p["asset_index"])
        sz_dec = int(p.get("sz_decimals", 2))
        scale = 10.0 ** max(0, 6 - sz_dec)
        arg = "0x" + hex(idx)[2:].rjust(64, "0")
        eligible.append((coin, p, idx, scale))
        eth_calls.append((PRECOMPILE_MARK_PX, arg))
        eth_calls.append((PRECOMPILE_ORACLE_PX, arg))
    if not eligible:
        return []
    try:
        raw_hexes = _eth_batch_call(client, eth_calls, rpc_url=rpc_url, allow_item_errors=True)
    except Exception:
        return []

    rows: list[L1ReadOracleRow] = []
    for i, (coin, p, idx, scale) in enumerate(eligible):
        try:
            mk_h = raw_hexes[i * 2]
            or_h = raw_hexes[i * 2 + 1]
            mk_raw = int(mk_h, 16) if mk_h and mk_h != "0x" else 0
            or_raw = int(or_h, 16) if or_h and or_h != "0x" else 0
            if mk_raw <= 0:
                continue
            l1_mark = mk_raw / scale
            l1_oracle = or_raw / scale if or_raw > 0 else l1_mark
            rest_mark = float(p["mark_px"])
            drift = (l1_mark - rest_mark) / rest_mark * 1e4 if rest_mark > 0 else 0.0
            rows.append(
                L1ReadOracleRow(
                    coin=coin,
                    asset_index=idx,
                    l1read_mark_px=round(l1_mark, 5),
                    l1read_oracle_px=round(l1_oracle, 5),
                    rest_mark_px=round(rest_mark, 5),
                    drift_bps=round(drift, 2),
                )
            )
        except Exception as exc:
            note_degraded(__name__, "l1read_precompile", exc)
    return rows


def _decode_v3_pool_state_from_hex(
    client: httpx.Client,
    pool: PoolSpec,
    slot0_hex: str,
    liq_hex: str,
    t0_hex: str,
    t1_hex: str,
    *,
    rpc_url: str = HYPEREVM_RPC_URL,
) -> dict[str, Any] | None:
    if not slot0_hex or len(slot0_hex) < 66:
        return None
    sqrt_x96 = int(slot0_hex[2:66], 16)
    if sqrt_x96 <= 0:
        return None

    liq = int(liq_hex, 16) if liq_hex and liq_hex != "0x" else 0
    t0_addr = ("0x" + t0_hex[-40:]).lower() if len(t0_hex) >= 42 else ""
    t1_addr = ("0x" + t1_hex[-40:]).lower() if len(t1_hex) >= 42 else ""

    base_addr, base_dec = HYPEREVM_TOKENS[pool.base_symbol]
    quote_addr, quote_dec = HYPEREVM_TOKENS[pool.quote_symbol]
    if t0_addr == base_addr.lower() and t1_addr == quote_addr.lower():
        price = decode_v3_price_from_sqrt_x96(sqrt_x96, dec0=base_dec, dec1=quote_dec, invert=False)
        t0_is_base, dec0 = True, base_dec
    elif t0_addr == quote_addr.lower() and t1_addr == base_addr.lower():
        price = decode_v3_price_from_sqrt_x96(sqrt_x96, dec0=quote_dec, dec1=base_dec, invert=True)
        t0_is_base, dec0 = False, quote_dec
    elif t0_addr == base_addr.lower() or t1_addr == base_addr.lower():
        d0_hex, d1_hex = _eth_batch_call(
            client,
            [(t0_addr, SEL_DECIMALS), (t1_addr, SEL_DECIMALS)],
            rpc_url=rpc_url,
            allow_item_errors=True,
        )
        dec0 = int(d0_hex, 16) if d0_hex and d0_hex != "0x" else 18
        dec1 = int(d1_hex, 16) if d1_hex and d1_hex != "0x" else 18
        t0_is_base = t0_addr == base_addr.lower()
        price = decode_v3_price_from_sqrt_x96(sqrt_x96, dec0=dec0, dec1=dec1, invert=not t0_is_base)
    else:
        return None

    if price <= 0:
        return None
    return {"price": price, "liquidity": liq, "sqrt_x96": sqrt_x96, "t0_is_base": t0_is_base, "dec0": dec0}


def read_v3_pool_state(
    client: httpx.Client,
    pool: PoolSpec,
    *,
    rpc_url: str = HYPEREVM_RPC_URL,
) -> dict[str, Any] | None:
    """Read live on-chain price, liquidity, sqrtPriceX96, and token ordering from a HyperEVM V3 pool."""
    slot0_hex, liq_hex, t0_hex, t1_hex = _eth_batch_call(
        client,
        [
            (pool.pool_address, SEL_SLOT0),
            (pool.pool_address, SEL_LIQUIDITY),
            (pool.pool_address, SEL_TOKEN0),
            (pool.pool_address, SEL_TOKEN1),
        ],
        rpc_url=rpc_url,
        allow_item_errors=True,
    )
    return _decode_v3_pool_state_from_hex(
        client,
        pool,
        slot0_hex,
        liq_hex,
        t0_hex,
        t1_hex,
        rpc_url=rpc_url,
    )


_DEFAULT_READ_V3_POOL_STATE = read_v3_pool_state


def read_v3_pool_price(client: httpx.Client, pool: PoolSpec, *, rpc_url: str = HYPEREVM_RPC_URL) -> tuple[float, int] | None:
    """Backwards-compatible wrapper returning ``(base_in_quote_price, active_liquidity)``."""
    st = read_v3_pool_state(client, pool, rpc_url=rpc_url)
    return (float(st["price"]), int(st["liquidity"])) if st else None


# --------------------------------------------------------------------------- HyperCore + Cross-Layer Scans


def fetch_hypercore_markets(client: httpx.Client, *, info_url: str = HYPERCORE_INFO_URL) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Fetch HyperCore perpetuals (``metaAndAssetCtxs``) and USDC spot markets (``spotMetaAndAssetCtxs``)."""
    def _post_info(req_type: str) -> Any:
        raw = client.post(info_url, json={"type": req_type})
        raw.raise_for_status()
        return raw.json()

    if _is_live_http_client(client):
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_perp = pool.submit(_post_info, "metaAndAssetCtxs")
            f_spot = pool.submit(_post_info, "spotMetaAndAssetCtxs")
            p_meta, p_ctxs = f_perp.result()
            s_meta, s_ctxs = f_spot.result()
    else:
        p_meta, p_ctxs = _post_info("metaAndAssetCtxs")
        s_meta, s_ctxs = _post_info("spotMetaAndAssetCtxs")

    perps: dict[str, dict[str, Any]] = {}
    for idx, (u, ctx) in enumerate(zip(p_meta.get("universe") or [], p_ctxs or [], strict=False)):
        if u.get("isDelisted"):
            continue
        coin = str(u.get("name") or "").strip()
        if not coin:
            continue
        mark = as_float(ctx.get("markPx"))
        mid = as_float(ctx.get("midPx")) if as_float(ctx.get("midPx")) > 0 else mark
        oracle = as_float(ctx.get("oraclePx")) if as_float(ctx.get("oraclePx")) > 0 else mark
        oi = as_float(ctx.get("openInterest")) * mark
        perps[coin] = {
            "coin": coin,
            "asset_index": idx,
            "sz_decimals": int(u.get("szDecimals", 2)),
            "mark_px": mark,
            "mid_px": mid,
            "oracle_px": oracle,
            "funding_hourly": as_float(ctx.get("funding")),
            "premium": as_float(ctx.get("premium")),
            "oi_usd": oi,
            "day_vol_usd": as_float(ctx.get("dayNtlVlm")),
        }

    tok_by_idx = {int(t["index"]): t for t in (s_meta.get("tokens") or [])}
    ctx_by_coin = {str(c.get("coin")): c for c in (s_ctxs or [])}

    spots: dict[str, dict[str, Any]] = {}
    for u in s_meta.get("universe") or []:
        ctx = ctx_by_coin.get(str(u.get("name")))
        toks = u.get("tokens") or []
        if not ctx or len(toks) < 2:
            continue
        t0 = tok_by_idx.get(int(toks[0]), {})
        t1 = tok_by_idx.get(int(toks[1]), {})
        if str(t1.get("name")) != "USDC":
            continue
        sym = str(t0.get("name") or "").strip()
        mid = as_float(ctx.get("midPx")) if as_float(ctx.get("midPx")) > 0 else as_float(ctx.get("markPx"))
        vol = as_float(ctx.get("dayNtlVlm"))
        if sym and mid > 0 and (sym not in spots or vol > spots[sym]["day_vol_usd"]):
            spots[sym] = {"token": sym, "pair": str(u.get("name")), "mid_px": mid, "day_vol_usd": vol}
    return perps, spots


HINT_CASH_CARRY = "cash_carry"
HINT_REVERSE_CARRY = "reverse_carry"
HINT_NEUTRAL = "neutral"
_HINT_LABELS_RU = {
    HINT_CASH_CARRY: "Cash&Carry (Лонг Spot + Шорт Perp)",
    HINT_REVERSE_CARRY: "Reverse Carry (Лонг Perp при наличии займа Spot)",
    HINT_NEUTRAL: "Нейтрально",
}
MIN_BASIS_SPOT_DAY_VOL_USD = 250_000.0


def strategy_hint_label(hint: object) -> str:
    return _HINT_LABELS_RU.get(str(hint), str(hint))


def compute_spot_perp_basis(
    perps: dict[str, dict[str, Any]],
    spots: dict[str, dict[str, Any]],
    *,
    min_spot_day_vol_usd: float = MIN_BASIS_SPOT_DAY_VOL_USD,
    default_borrow_apr_pct: float = 5.0,
) -> list[SpotPerpBasisRow]:
    """Match HyperCore spot markets to their perpetuals and rank Cash-and-Carry opportunities."""
    out: list[SpotPerpBasisRow] = []
    for sp_sym, sp in spots.items():
        perp_coin = SPOT_TO_PERP_ALIAS.get(sp_sym, sp_sym)
        if perp_coin not in perps:
            continue
        p = perps[perp_coin]
        spot_mid = float(sp["mid_px"])
        perp_mark = float(p["mark_px"])
        if spot_mid <= 0 or perp_mark <= 0:
            continue
        if not (0.5 <= perp_mark / spot_mid <= 2.0):
            continue
        if float(sp["day_vol_usd"]) < min_spot_day_vol_usd:
            # Illiquid spot books (e.g. AZTEC with $252/day) print meaningless 2,800+ bps "basis".
            continue
        basis_bps = (perp_mark - spot_mid) / spot_mid * 1e4
        fund_h_bps = float(p["funding_hourly"]) * 1e4
        fund_apr = float(p["funding_hourly"]) * 24.0 * 365.0 * 100.0
        if fund_apr >= 12.0:
            hint = HINT_CASH_CARRY
        elif fund_apr <= -12.0:
            hint = HINT_REVERSE_CARRY
        else:
            hint = HINT_NEUTRAL
        est_rev_net = round(-fund_apr - default_borrow_apr_pct, 2) if hint == HINT_REVERSE_CARRY else None
        out.append(
            SpotPerpBasisRow(
                spot_token=sp_sym,
                perp_coin=perp_coin,
                spot_mid=spot_mid,
                perp_mark=perp_mark,
                basis_bps=round(basis_bps, 2),
                funding_hourly_bps=round(fund_h_bps, 3),
                funding_apr_pct=round(fund_apr, 2),
                spot_day_vol_usd=round(float(sp["day_vol_usd"]), 2),
                perp_oi_usd=round(float(p["oi_usd"]), 2),
                strategy_hint=hint,
                est_reverse_carry_net_apr_pct=est_rev_net,
            )
        )
    out.sort(key=lambda r: (-r.spot_day_vol_usd, -abs(r.funding_apr_pct)))
    return out


def scan_hyperevm_vs_hypercore_arb(
    client: httpx.Client,
    perps: dict[str, dict[str, Any]],
    spots: dict[str, dict[str, Any]],
    *,
    pools: tuple[PoolSpec, ...] = DEFAULT_HYPEREVM_POOLS,
    core_fee_bps: float = 4.5,
    core_spot_fee_bps: float | None = None,
    core_hedge_slip_5k_bps: float = 1.0,
    core_hedge_slip_25k_bps: float = 2.5,
    core_hedge_slip_100k_bps: float = 6.0,
    usdt0_per_usdc: float = 1.0,
    stable_leg_fee_bps: float = 1.0,
    stable_leg_slip_5k_bps: float = 0.2,
    stable_leg_slip_25k_bps: float = 0.5,
    stable_leg_slip_100k_bps: float = 1.5,
    rpc_url: str = HYPEREVM_RPC_URL,
) -> list[EvmPoolArbOpportunity]:
    """Compare live HyperEVM V3 pool prices against HyperCore with peg normalization & V3 slippage."""
    spot_taker_bps = float(core_spot_fee_bps) if core_spot_fee_bps is not None else (7.0 if core_fee_bps == 4.5 else core_fee_bps)

    def _core_usd_and_fee(perp_coin: str) -> tuple[float, float]:
        for sp_k, p_k in SPOT_TO_PERP_ALIAS.items():
            if p_k == perp_coin and sp_k in spots and spots[sp_k]["day_vol_usd"] > 100_000:
                return float(spots[sp_k]["mid_px"]), spot_taker_bps
        return float(perps.get(perp_coin, {}).get("mid_px", 0.0)), core_fee_bps

    eligible_pools: list[tuple[PoolSpec, float, float, float, float]] = []
    for pool in pools:
        base_usd, base_core_fee = _core_usd_and_fee(pool.core_base_perp)
        if base_usd <= 0:
            continue
        if pool.core_quote_perp is None:
            core_ref = base_usd
            quote_usd = 1.0
            eff_core_fee_bps = base_core_fee
        else:
            quote_usd, quote_core_fee = _core_usd_and_fee(pool.core_quote_perp)
            if quote_usd <= 0:
                continue
            core_ref = base_usd / quote_usd
            # Cross-asset pools (e.g. UBTC/WHYPE, UETH/WHYPE) require hedging BOTH base and quote legs on HyperCore.
            eff_core_fee_bps = base_core_fee + quote_core_fee
        eligible_pools.append((pool, base_usd, quote_usd, core_ref, eff_core_fee_bps))

    pool_states: list[dict[str, Any] | None] = []
    if eligible_pools and read_v3_pool_state is _DEFAULT_READ_V3_POOL_STATE and len(eligible_pools) > 1:
        batch_calls: list[tuple[str, str]] = []
        for pool, _b, _q, _r, _f in eligible_pools:
            batch_calls.append((pool.pool_address, SEL_SLOT0))
            batch_calls.append((pool.pool_address, SEL_LIQUIDITY))
            batch_calls.append((pool.pool_address, SEL_TOKEN0))
            batch_calls.append((pool.pool_address, SEL_TOKEN1))
        try:
            raw_hexes = _eth_batch_call(client, batch_calls, rpc_url=rpc_url, allow_item_errors=True)
        except Exception:
            raw_hexes = []
        if len(raw_hexes) == len(batch_calls):
            for idx, (pool, _b, _q, _r, _f) in enumerate(eligible_pools):
                try:
                    st = _decode_v3_pool_state_from_hex(
                        client,
                        pool,
                        raw_hexes[idx * 4],
                        raw_hexes[idx * 4 + 1],
                        raw_hexes[idx * 4 + 2],
                        raw_hexes[idx * 4 + 3],
                        rpc_url=rpc_url,
                    )
                except Exception:
                    st = None
                pool_states.append(st)
        else:
            for pool, _b, _q, _r, _f in eligible_pools:
                try:
                    pool_states.append(read_v3_pool_state(client, pool, rpc_url=rpc_url))
                except Exception:
                    pool_states.append(None)
    else:
        for pool, _b, _q, _r, _f in eligible_pools:
            try:
                pool_states.append(read_v3_pool_state(client, pool, rpc_url=rpc_url))
            except Exception:
                pool_states.append(None)

    results: list[EvmPoolArbOpportunity] = []
    for (pool, base_usd, quote_usd, core_ref, eff_core_fee_bps), st in zip(eligible_pools, pool_states, strict=False):
        if st is None:
            continue
        evm_px = float(st["price"])
        liq = int(st["liquidity"])
        if evm_px <= 0 or not (0.5 <= evm_px / core_ref <= 2.0):
            continue

        gross_bps = (evm_px - core_ref) / core_ref * 1e4
        # Normalize USDT0-quoted pools into true USDC via live on-chain 1bp stable pool
        if pool.quote_symbol == "USDT0":
            evm_px_usdc = evm_px / max(usdt0_per_usdc, 0.9)
            peg_adj_bps = (evm_px_usdc - core_ref) / core_ref * 1e4
            extra_stable_fee = stable_leg_fee_bps
        else:
            peg_adj_bps = gross_bps
            extra_stable_fee = 0.0

        token0_usd = base_usd if st["t0_is_base"] else quote_usd
        # Constant-product execution price impact on a USD clip C against virtual reserve V_virt is
        # C / (V_virt + C) when selling exact base into the pool (peg_adj_bps > 0) and C / (V_virt - C)
        # when buying exact base out of the pool (peg_adj_bps <= 0), invariant to token0/token1 sort order.
        sell_base_on_evm = peg_adj_bps > 0
        evm_base_side = "sell" if sell_base_on_evm else "buy"
        v_depth_usd, slips = compute_v3_virtual_depth_and_slippage(
            liq,
            int(st["sqrt_x96"]),
            dec0=int(st["dec0"]),
            token0_usd=token0_usd,
            side=evm_base_side,
            tick_spacing_bps=max(1.0, float(pool.fee_bps) * 2.0),
        )
        core_legs = 2.0 if pool.core_quote_perp is not None else 1.0
        stable_legs = 1.0 if pool.quote_symbol == "USDT0" else 0.0
        tot_slip_5k = _combine_leg_slippage_bps(slips[5_000.0], core_legs * core_hedge_slip_5k_bps + stable_legs * stable_leg_slip_5k_bps)
        tot_slip_25k = _combine_leg_slippage_bps(slips[25_000.0], core_legs * core_hedge_slip_25k_bps + stable_legs * stable_leg_slip_25k_bps)
        tot_slip_100k = _combine_leg_slippage_bps(slips[100_000.0], core_legs * core_hedge_slip_100k_bps + stable_legs * stable_leg_slip_100k_bps)
        net_bps = abs(peg_adj_bps) - pool.fee_bps - eff_core_fee_bps - extra_stable_fee
        net_5k = net_bps - tot_slip_5k
        net_25k = net_bps - tot_slip_25k
        direction = "Buy Core → Sell EVM" if peg_adj_bps > 0 else "Buy EVM → Sell Core"

        results.append(
            EvmPoolArbOpportunity(
                dex=pool.dex,
                label=pool.label,
                pool_address=pool.pool_address,
                evm_price=round(evm_px, 6),
                core_ref_price=round(core_ref, 6),
                gross_spread_bps=round(gross_bps, 2),
                peg_adjusted_spread_bps=round(peg_adj_bps, 2),
                pool_fee_bps=pool.fee_bps,
                core_fee_bps=round(eff_core_fee_bps, 2),
                stable_leg_fee_bps=extra_stable_fee,
                net_arb_bps=round(net_bps, 2),
                direction=direction,
                active_liquidity_raw=liq,
                virtual_depth_usd=v_depth_usd,
                slippage_5k_bps=tot_slip_5k,
                slippage_25k_bps=tot_slip_25k,
                slippage_100k_bps=tot_slip_100k,
                net_arb_25k_bps=round(net_25k, 2),
                executable=(net_5k > 0.0) and (liq > 0) and (tot_slip_5k < 9999.0),
            )
        )
    results.sort(key=lambda r: -r.net_arb_bps)
    return results


def fetch_hl_vault_intelligence(
    client: httpx.Client,
    *,
    vault_address: str = HLP_VAULT_ADDRESS,
    info_url: str = HYPERCORE_INFO_URL,
) -> list[VaultIntelRow]:
    """Read HLP parent vault and its child strategy / liquidator vaults (TVL, APR, live exposure)."""
    r = client.post(info_url, json={"type": "vaultDetails", "vaultAddress": vault_address})
    r.raise_for_status()
    vd = r.json() or {}
    if not isinstance(vd, dict) or not vd.get("name"):
        return []

    def _extract_tvl(detail: dict[str, Any]) -> float:
        for p_name, p_data in detail.get("portfolio") or []:
            if p_name == "allTime":
                hist = (p_data or {}).get("accountValueHistory") or []
                if hist:
                    return as_float(hist[-1][1])
        return 0.0

    def _fetch_ch_stats(addr: str) -> tuple[int, float, float]:
        cr = client.post(info_url, json={"type": "clearinghouseState", "user": addr})
        if cr.status_code != 200:
            return 0, 0.0, 0.0
        ch = cr.json() or {}
        ms = ch.get("marginSummary") or {}
        eq = as_float(ms.get("accountValue"))
        ntl = as_float(ms.get("totalNtlPos"))
        m_used = as_float(ms.get("totalMarginUsed"))
        pos_cnt = sum(1 for a in (ch.get("assetPositions") or []) if abs(as_float((a.get("position") or {}).get("szi"))) > 1e-12)
        util = (m_used / eq * 100.0) if eq > 0 else 0.0
        return pos_cnt, ntl, util

    rel = vd.get("relationship") or {}
    children = list(((rel.get("data") or {}).get("childAddresses") or [])[:6]) if isinstance(rel, dict) else []

    def _fetch_child_row(c_addr: str) -> VaultIntelRow | None:
        try:
            cd_r = client.post(info_url, json={"type": "vaultDetails", "vaultAddress": c_addr})
            if cd_r.status_code != 200:
                return None
            cd = cd_r.json() or {}
            c_pos, c_ntl, c_util = _fetch_ch_stats(str(c_addr))
            return VaultIntelRow(
                name=str(cd.get("name") or c_addr[:10]),
                address=str(c_addr),
                tvl_usd=round(_extract_tvl(cd), 2),
                apr_pct=round(as_float(cd.get("apr")) * 100.0, 2),
                open_positions_count=c_pos,
                total_notional_usd=round(c_ntl, 2),
                margin_utilization_pct=round(c_util, 2),
            )
        except Exception:
            return None

    if _is_live_http_client(client) and children:
        with ThreadPoolExecutor(max_workers=min(6, len(children) + 1)) as pool:
            f_parent = pool.submit(_fetch_ch_stats, vault_address)
            child_futures = [pool.submit(_fetch_child_row, str(c_addr)) for c_addr in children]
            pos_cnt, ntl, util = f_parent.result()
            child_rows = [f.result() for f in child_futures]
    else:
        pos_cnt, ntl, util = _fetch_ch_stats(vault_address)
        child_rows = [_fetch_child_row(str(c_addr)) for c_addr in children]

    rows: list[VaultIntelRow] = [
        VaultIntelRow(
            name=str(vd.get("name")),
            address=vault_address,
            tvl_usd=round(_extract_tvl(vd), 2),
            apr_pct=round(as_float(vd.get("apr")) * 100.0, 2),
            open_positions_count=pos_cnt,
            total_notional_usd=round(ntl, 2),
            margin_utilization_pct=round(util, 2),
        )
    ]
    rows.extend(row for row in child_rows if row is not None)
    return rows


def extract_extreme_funding_markets(perps: dict[str, dict[str, Any]], *, min_oi_usd: float = 2_000_000.0, top_n: int = 8) -> list[FundingExtremumRow]:
    """Identify liquid HyperCore perpetuals with the strongest positive/negative funding dislocations."""
    rows: list[FundingExtremumRow] = []
    for p in perps.values():
        if float(p["oi_usd"]) < min_oi_usd:
            continue
        f_h = float(p["funding_hourly"])
        rows.append(
            FundingExtremumRow(
                coin=str(p["coin"]),
                mark_px=float(p["mark_px"]),
                funding_hourly_bps=round(f_h * 1e4, 3),
                funding_apr_pct=round(f_h * 24.0 * 365.0 * 100.0, 1),
                open_interest_usd=round(float(p["oi_usd"]), 0),
                day_vol_usd=round(float(p["day_vol_usd"]), 0),
                premium_bps=round(float(p["premium"]) * 1e4, 2),
            )
        )
    rows.sort(key=lambda r: -abs(r.funding_apr_pct))
    return rows[:top_n]


def _decode_erc20_balance_hex(raw_hex: str, decimals: int = 18) -> float | None:
    try:
        if not raw_hex or raw_hex == "0x":
            return None
        val = int(raw_hex, 16)
        return float(val) / (10.0 ** int(decimals))
    except Exception:
        return None


def _encode_balance_of_data(holder_address: str) -> str:
    return SEL_BALANCE_OF + holder_address.lower().replace("0x", "").rjust(64, "0")


def read_erc20_balance(
    client: httpx.Client,
    token_address: str,
    holder_address: str,
    *,
    decimals: int = 18,
    rpc_url: str = HYPEREVM_RPC_URL,
) -> float | None:
    """Read real ERC-20 ``balanceOf(holder_address)`` token reserves to verify true pool TVL."""
    try:
        raw_hex = eth_call(client, token_address, _encode_balance_of_data(holder_address), rpc_url=rpc_url)
        return _decode_erc20_balance_hex(raw_hex, decimals=decimals)
    except Exception:
        return None


_DEFAULT_READ_ERC20_BALANCE = read_erc20_balance


def scan_stable_peg_sweep_opportunities(
    client: httpx.Client,
    *,
    rpc_url: str = HYPEREVM_RPC_URL,
    min_net_edge_bps: float = 1.5,
    equilibrium_offset_bps: float = DEFAULT_USDT0_EQUILIBRIUM_DISCOUNT_BPS,
) -> list[StablePegSweepOpportunity]:
    """Scan HyperEVM 1bp ``USDC/USDT0`` pools for latency-insensitive stablecoin peg-sweep edge.

    Unlike volatile ``HyperCore <-> HyperEVM`` HFT spot arbitrage (which requires ``<= 100ms`` RPC
    RTT), stablecoin peg dislocations persist across minutes/hours and remain executable even when
    public JSON-RPC latency is ``120-450ms``. Also reports structural-equilibrium-adjusted
    dislocation (past Hyperliquid's ~10 bps native USDC margin premium) and real ERC-20 ``balanceOf`` TVL.
    """
    if not STABLE_PEG_POOLS:
        return []
    usdc_addr = HYPEREVM_TOKENS["USDC"][0].lower()
    usdt0_addr = HYPEREVM_TOKENS["USDT0"][0].lower()
    batch_balances = read_erc20_balance is _DEFAULT_READ_ERC20_BALANCE
    eth_calls: list[tuple[str, str]] = []
    stride = 5 if batch_balances else 3
    for _name, pool_addr, _fee_bps in STABLE_PEG_POOLS:
        eth_calls.append((pool_addr, SEL_SLOT0))
        eth_calls.append((pool_addr, SEL_LIQUIDITY))
        eth_calls.append((pool_addr, SEL_TOKEN0))
        if batch_balances:
            bal_data = _encode_balance_of_data(pool_addr)
            eth_calls.append((usdc_addr, bal_data))
            eth_calls.append((usdt0_addr, bal_data))
    try:
        raw_hexes = _eth_batch_call(client, eth_calls, rpc_url=rpc_url, allow_item_errors=True)
    except Exception:
        return []

    out: list[StablePegSweepOpportunity] = []
    for idx, (name, pool_addr, fee_bps) in enumerate(STABLE_PEG_POOLS):
        try:
            base = idx * stride
            s0 = raw_hexes[base]
            liq_h = raw_hexes[base + 1]
            t0_h = raw_hexes[base + 2]
            liq_raw = int(liq_h or "0x0", 16)
            if not s0 or len(s0) < 66 or liq_raw <= 0:
                continue
            sq = int(s0[2:66], 16)
            t0_is_usdc = _token0_is_usdc(t0_h)
            px = decode_v3_price_from_sqrt_x96(sq, dec0=6, dec1=6, invert=not t0_is_usdc)
            if not (0.95 <= px <= 1.05):
                continue
            peg_disc_bps = round((px - 1.0) * 1e4, 2)
            abs_disc = abs(peg_disc_bps)
            net_0 = round(abs_disc - float(fee_bps), 2)

            def _side_for(sign_bps: float) -> tuple[str, str]:
                # >= 0: the pool pays more USDT0 per USDC than the reference -> sell USDC for USDT0.
                if sign_bps >= 0.0:
                    return "USDC -> USDT0", ("sell" if t0_is_usdc else "buy")
                return "USDT0 -> USDC", ("buy" if t0_is_usdc else "sell")

            direction, swap_side = _side_for(peg_disc_bps)
            v_depth_usd, impacts = compute_v3_virtual_depth_and_slippage(
                liq_raw,
                sq,
                dec0=6,
                token0_usd=1.0,
                side=swap_side,
                tick_spacing_bps=1.0,
            )
            slip_5k = round(min(9999.0, max(0.0, float(impacts.get(5_000.0, 9999.0)))), 2)
            slip_25k = round(min(9999.0, max(0.0, float(impacts.get(25_000.0, 9999.0)))), 2)
            slip_100k = round(min(9999.0, max(0.0, float(impacts.get(100_000.0, 9999.0)))), 2)
            net_5k = round(net_0 - slip_5k, 2)
            net_25k = round(net_0 - slip_25k, 2)
            if batch_balances:
                bal_usdc = _decode_erc20_balance_hex(raw_hexes[base + 3], decimals=6)
                bal_usdt0 = _decode_erc20_balance_hex(raw_hexes[base + 4], decimals=6)
            else:
                bal_usdc = read_erc20_balance(client, usdc_addr, pool_addr, decimals=6, rpc_url=rpc_url)
                bal_usdt0 = read_erc20_balance(client, usdt0_addr, pool_addr, decimals=6, rpc_url=rpc_url)
            onchain_tvl = (
                round(max(0.0, bal_usdc + bal_usdt0), 2)
                if (bal_usdc is not None and bal_usdt0 is not None)
                else None
            )
            eq_disloc_bps = round(peg_disc_bps - float(equilibrium_offset_bps), 2)
            eq_direction, eq_swap_side = _side_for(eq_disloc_bps)
            if eq_swap_side == swap_side:
                eq_slip_5k, eq_slip_25k = slip_5k, slip_25k
            else:
                _, eq_impacts = compute_v3_virtual_depth_and_slippage(
                    liq_raw,
                    sq,
                    dec0=6,
                    token0_usd=1.0,
                    side=eq_swap_side,
                    tick_spacing_bps=1.0,
                )
                eq_slip_5k = round(min(9999.0, max(0.0, float(eq_impacts.get(5_000.0, 9999.0)))), 2)
                eq_slip_25k = round(min(9999.0, max(0.0, float(eq_impacts.get(25_000.0, 9999.0)))), 2)
            eq_net_edge = abs(eq_disloc_bps) - float(fee_bps) - min(eq_slip_5k, eq_slip_25k)
            tvl_ok = onchain_tvl is None or onchain_tvl >= 50_000.0
            disloc_exec = bool(abs(eq_disloc_bps) >= 15.0 and eq_net_edge >= float(min_net_edge_bps) and tvl_ok)
            out.append(
                StablePegSweepOpportunity(
                    pool_label=name,
                    pool_address=pool_addr,
                    usdt0_per_usdc=round(px, 6),
                    peg_discount_bps=peg_disc_bps,
                    pool_fee_bps=round(float(fee_bps), 2),
                    net_peg_arb_bps=net_0,
                    direction=direction,
                    active_liquidity_raw=liq_raw,
                    virtual_depth_usd=v_depth_usd,
                    slippage_5k_bps=slip_5k,
                    slippage_25k_bps=slip_25k,
                    slippage_100k_bps=slip_100k,
                    net_peg_arb_25k_bps=net_25k,
                    executable=bool(max(net_5k, net_25k) >= float(min_net_edge_bps)),
                    onchain_tvl_usd=onchain_tvl,
                    equilibrium_dislocation_bps=eq_disloc_bps,
                    dislocation_executable=disloc_exec,
                    equilibrium_direction=eq_direction,
                    equilibrium_slippage_5k_bps=eq_slip_5k,
                    equilibrium_slippage_25k_bps=eq_slip_25k,
                )
            )
        except Exception as exc:
            note_degraded(__name__, "stable_peg_sweep.pool", exc)
    out.sort(key=lambda r: -r.net_peg_arb_25k_bps)
    return out


def scan_lst_depeg_opportunities(
    client: httpx.Client,
    *,
    hype_usd: float,
    nav_anchor_ratio: float | None = None,
    min_fallback_anchor_ratio: float | None = None,
    rpc_url: str = HYPEREVM_RPC_URL,
    min_onchain_tvl_usd: float = 500_000.0,
    max_slip_25k_bps: float = 5.0,
    dex_reversion_min_discount_bps: float = 25.0,
    unstake_hedge_min_discount_bps: float = 50.0,
) -> list[LstDepegOpportunity]:
    """Scan liquid Nest (Algebra ``globalState()``) & PRJX V3 ``kHYPE/WHYPE`` pools for zero-silo depeg overlay.

    Verifies real ERC-20 ``balanceOf`` reserves alongside virtual depth so illiquid DEX pools
    (``feUSD``, ``USDXL``, ``stHYPE``, ``LHYPE``) can never spoof capacity via narrow active ticks.
    """
    if hype_usd <= 0.0 or not LST_DEPEG_POOLS:
        return []
    whype_addr = HYPEREVM_TOKENS["WHYPE"][0].lower()

    phase1_calls: list[tuple[str, str]] = []
    for _label, pool_addr, _base_sym, _quote_sym, _fee_bps, is_algebra in LST_DEPEG_POOLS:
        phase1_calls.append((pool_addr, SEL_TOKEN0))
        phase1_calls.append((pool_addr, SEL_TOKEN1))
        phase1_calls.append((pool_addr, SEL_GLOBAL_STATE if is_algebra else SEL_SLOT0))
        phase1_calls.append((pool_addr, SEL_LIQUIDITY))
    try:
        phase1_hexes = _eth_batch_call(client, phase1_calls, rpc_url=rpc_url, allow_item_errors=True)
    except Exception:
        return []

    parsed_pools: list[dict[str, Any]] = []
    for idx, (label, pool_addr, base_sym, quote_sym, fee_bps, is_algebra) in enumerate(LST_DEPEG_POOLS):
        try:
            t0_h, t1_h, state_hex, liq_h = phase1_hexes[idx * 4 : idx * 4 + 4]
            if not t0_h or len(t0_h) < 42 or not t1_h or len(t1_h) < 42:
                continue
            t0 = ("0x" + t0_h[-40:]).lower()
            t1 = ("0x" + t1_h[-40:]).lower()
            if whype_addr not in (t0, t1):
                continue
            if is_algebra and (not state_hex or len(state_hex) < 66):
                try:
                    state_hex = eth_call(client, pool_addr, SEL_SLOT0, rpc_url=rpc_url)
                except Exception:
                    state_hex = ""
            liq_raw = int(liq_h or "0x0", 16)
            if not state_hex or len(state_hex) < 66 or liq_raw <= 0:
                continue
            sq = int(state_hex[2:66], 16)
            if sq <= 0:
                continue
            t0_is_whype = t0 == whype_addr
            # Price of kHYPE in WHYPE: if token0 is WHYPE, 1 kHYPE = 1 / (token1/token0) = invert=True
            px_khype_in_whype = decode_v3_price_from_sqrt_x96(sq, dec0=18, dec1=18, invert=t0_is_whype)
            if not (0.80 <= px_khype_in_whype <= 1.50):
                continue
            parsed_pools.append(
                {
                    "label": label,
                    "pool_addr": pool_addr,
                    "base_sym": base_sym,
                    "quote_sym": quote_sym,
                    "fee_bps": float(fee_bps),
                    "t0": t0,
                    "t1": t1,
                    "t0_is_whype": t0_is_whype,
                    "sq": sq,
                    "liq_raw": liq_raw,
                    "px": px_khype_in_whype,
                }
            )
        except Exception as exc:
            note_degraded(__name__, "lst_depeg.pool_state", exc)

    if not parsed_pools:
        return []

    batch_balances = read_erc20_balance is _DEFAULT_READ_ERC20_BALANCE
    bal_hexes: list[str] = []
    if batch_balances:
        bal_calls: list[tuple[str, str]] = []
        for item in parsed_pools:
            bal_data = _encode_balance_of_data(item["pool_addr"])
            bal_calls.append((item["t0"], bal_data))
            bal_calls.append((item["t1"], bal_data))
        try:
            bal_hexes = _eth_batch_call(client, bal_calls, rpc_url=rpc_url, allow_item_errors=True)
        except Exception:
            return []

    raw_reads: list[dict[str, Any]] = []
    for idx, item in enumerate(parsed_pools):
        try:
            if batch_balances:
                b0 = _decode_erc20_balance_hex(bal_hexes[idx * 2], decimals=18)
                b1 = _decode_erc20_balance_hex(bal_hexes[idx * 2 + 1], decimals=18)
            else:
                b0 = read_erc20_balance(client, item["t0"], item["pool_addr"], decimals=18, rpc_url=rpc_url)
                b1 = read_erc20_balance(client, item["t1"], item["pool_addr"], decimals=18, rpc_url=rpc_url)
            if b0 is None or b1 is None:
                continue
            t0_is_whype = bool(item["t0_is_whype"])
            px_khype_in_whype = float(item["px"])
            whype_bal = b0 if t0_is_whype else b1
            khype_bal = b1 if t0_is_whype else b0
            onchain_tvl = round((whype_bal + khype_bal * px_khype_in_whype) * hype_usd, 2)
            token0_usd = hype_usd if t0_is_whype else hype_usd * px_khype_in_whype
            v_depth_usd, impacts = compute_v3_virtual_depth_and_slippage(
                int(item["liq_raw"]),
                int(item["sq"]),
                dec0=18,
                token0_usd=token0_usd,
                clips_usd=(5_000.0, 25_000.0, 50_000.0),
                side="sell" if t0_is_whype else "buy",
                tick_spacing_bps=1.0,
            )
            raw_reads.append(
                {
                    "label": item["label"],
                    "pool_addr": item["pool_addr"],
                    "base_sym": item["base_sym"],
                    "quote_sym": item["quote_sym"],
                    "fee_bps": item["fee_bps"],
                    "px": px_khype_in_whype,
                    "tvl": onchain_tvl,
                    "v_depth": v_depth_usd,
                    "slip_25k": float(impacts.get(25_000.0, 9999.0)),
                    "slip_50k": float(impacts.get(50_000.0, 9999.0)),
                }
            )
        except Exception as exc:
            note_degraded(__name__, "lst_depeg.pool_depth", exc)
    if not raw_reads:
        return []
    for r in raw_reads:
        r["liq_ok"] = bool(r["tvl"] >= float(min_onchain_tvl_usd) and r["slip_25k"] <= float(max_slip_25k_bps))

    # Never override an explicitly supplied authoritative redemption NAV with any DEX quote,
    # and never let thin/unqualified pools inflate the fallback reference anchor.
    if nav_anchor_ratio is not None and float(nav_anchor_ratio) > 0.0:
        anchor_ref: float | None = float(nav_anchor_ratio)
    else:
        qualified_pxs = [r["px"] for r in raw_reads if r["liq_ok"]]
        if qualified_pxs:
            best_qual_px = max(qualified_pxs)
            anchor_ref = (
                max(best_qual_px, float(min_fallback_anchor_ratio))
                if (min_fallback_anchor_ratio is not None and float(min_fallback_anchor_ratio) > 0.0)
                else best_qual_px
            )
        else:
            anchor_ref = None

    out_lst: list[LstDepegOpportunity] = []
    for r in raw_reads:
        liq_ok = bool(r["liq_ok"])
        pool_anchor = anchor_ref if anchor_ref is not None else float(r["px"])
        disc_bps = round(((pool_anchor - r["px"]) / max(pool_anchor, 1e-12)) * 1e4, 2) if anchor_ref is not None else 0.0
        out_lst.append(
            LstDepegOpportunity(
                pool_label=r["label"],
                pool_address=r["pool_addr"],
                base_symbol=r["base_sym"],
                quote_symbol=r["quote_sym"],
                pool_price_in_quote=round(r["px"], 6),
                nav_anchor_price=round(pool_anchor, 6),
                nav_discount_bps=disc_bps,
                pool_fee_bps=round(r["fee_bps"], 2),
                onchain_tvl_usd=r["tvl"],
                virtual_depth_usd=r["v_depth"],
                slippage_25k_bps=round(r["slip_25k"], 2),
                slippage_50k_bps=round(r["slip_50k"], 2),
                dex_reversion_actionable=bool(liq_ok and anchor_ref is not None and disc_bps >= float(dex_reversion_min_discount_bps)),
                unstake_hedge_actionable=bool(liq_ok and anchor_ref is not None and disc_bps >= float(unstake_hedge_min_discount_bps)),
            )
        )
    out_lst.sort(key=lambda x: -x.nav_discount_bps)
    return out_lst


def run_hyperevm_defi_scan(
    client: httpx.Client | None = None,
    *,
    rpc_url: str | None = None,
    info_url: str = HYPERCORE_INFO_URL,
    max_spot_arb_rpc_latency_ms: float | None = None,
    max_observation_rpc_latency_ms: float | None = None,
    candidate_urls: Iterable[str] | str | None = None,
    probe_timeout_s: float | None = None,
    use_default_rpc_pool: bool = False,
    lst_nav_anchor_ratio: float | None = None,
    lst_min_fallback_anchor_ratio: float | None = None,
) -> HyperEVMDefiSnapshot:
    eff_primary = _validate_rpc_url((rpc_url or "").strip() or default_hyperevm_rpc_url())
    eff_probe_timeout = (
        float(probe_timeout_s)
        if probe_timeout_s is not None
        else _env_float("HL_HYPEREVM_RPC_PROBE_TIMEOUT_S", DEFAULT_RPC_PROBE_TIMEOUT_S)
    )
    eff_max_latency_ms = (
        float(max_spot_arb_rpc_latency_ms)
        if max_spot_arb_rpc_latency_ms is not None
        else _env_float("HL_HYPEREVM_MAX_ARB_RPC_LATENCY_MS", DEFAULT_MAX_SPOT_ARB_RPC_LATENCY_MS)
    )
    obs_env_raw = os.getenv("HL_HYPEREVM_MAX_OBS_RPC_LATENCY_MS", "").strip()
    arb_env_raw = os.getenv("HL_HYPEREVM_MAX_ARB_RPC_LATENCY_MS", "").strip()
    if max_observation_rpc_latency_ms is not None:
        eff_obs_latency_ms = max(eff_max_latency_ms, float(max_observation_rpc_latency_ms))
    elif obs_env_raw:
        eff_obs_latency_ms = max(
            eff_max_latency_ms,
            _env_float("HL_HYPEREVM_MAX_OBS_RPC_LATENCY_MS", DEFAULT_MAX_OBSERVATION_RPC_LATENCY_MS),
        )
    elif max_spot_arb_rpc_latency_ms is not None or arb_env_raw:
        eff_obs_latency_ms = eff_max_latency_ms
    else:
        eff_obs_latency_ms = max(eff_max_latency_ms, DEFAULT_MAX_OBSERVATION_RPC_LATENCY_MS)
    eff_candidates: Iterable[str] | str | None = candidate_urls
    if eff_candidates is None and use_default_rpc_pool and not os.getenv("HL_HYPEREVM_RPC_URLS", "").strip():
        eff_candidates = DEFAULT_HYPEREVM_RPC_CANDIDATES
    owns = client is None
    http = (
        make_client(timeout=DEFAULT_RPC_TIMEOUT_S, max_connections=32, max_keepalive_connections=16, retries=2)
        if owns
        else client
    )
    use_parallel = owns and _is_live_http_client(http)
    try:
        if eff_candidates is not None or os.getenv("HL_HYPEREVM_RPC_URLS", "").strip():
            selected_rpc_url, _ = resolve_hyperevm_rpc_url(
                http,
                primary_url=eff_primary,
                candidate_urls=eff_candidates,
                probe_timeout_s=eff_probe_timeout,
                parallel=use_parallel,
            )
        else:
            selected_rpc_url = eff_primary

        if use_parallel:
            with ThreadPoolExecutor(max_workers=6) as pool:
                # Wave A: independent RPC health, CEX equilibrium, HyperCore markets, and HLP vaults
                f_chain = pool.submit(fetch_hyperevm_chain_health, http, rpc_url=selected_rpc_url)
                f_cex = pool.submit(fetch_cex_usdc_usdt_equilibrium_bps, http)
                f_mkts = pool.submit(fetch_hypercore_markets, http, info_url=info_url)
                f_vaults = pool.submit(fetch_hl_vault_intelligence, http, info_url=info_url)

                chain_raw = f_chain.result()
                usdt0_eq_bps, usdt0_eq_src = f_cex.result()
                perps, spots = f_mkts.result()
                chain = apply_usdt0_equilibrium(chain_raw, usdt0_eq_bps, usdt0_eq_src)

                # Wave B: independent RPC/pool scans that depend on Wave A outputs (vaults keep running!)
                f_stable = (
                    pool.submit(
                        scan_stable_peg_sweep_opportunities,
                        http,
                        rpc_url=selected_rpc_url,
                        equilibrium_offset_bps=usdt0_eq_bps,
                    )
                    if DEFAULT_HYPEREVM_POOLS
                    else None
                )
                f_l1 = pool.submit(fetch_hyperevm_l1_read_precompiles, http, perps, rpc_url=selected_rpc_url)
                exec_latency_blocked = chain.rpc_latency_ms > eff_max_latency_ms
                if chain.rpc_latency_ms > eff_obs_latency_ms:
                    f_arb = None
                    spot_arb_skipped_reason: str | None = "high_rpc_latency"
                else:
                    f_arb = pool.submit(
                        scan_hyperevm_vs_hypercore_arb,
                        http,
                        perps,
                        spots,
                        usdt0_per_usdc=chain.usdt0_per_usdc,
                        rpc_url=selected_rpc_url,
                    )
                    spot_arb_skipped_reason = "high_rpc_latency" if exec_latency_blocked else None

                hype_px_scan = float((perps.get("HYPE") or {}).get("mark_px") or 0.0)
                f_lst = (
                    pool.submit(
                        scan_lst_depeg_opportunities,
                        http,
                        hype_usd=hype_px_scan,
                        nav_anchor_ratio=lst_nav_anchor_ratio,
                        min_fallback_anchor_ratio=lst_min_fallback_anchor_ratio,
                        rpc_url=selected_rpc_url,
                    )
                    if hype_px_scan > 0.0
                    else None
                )

                # Pure CPU computations overlap with Wave B I/O
                basis = compute_spot_perp_basis(perps, spots)
                ext = extract_extreme_funding_markets(perps)

                stable_peg_arb = f_stable.result() if f_stable is not None else []
                l1_oracles = f_l1.result()
                arb: list[EvmPoolArbOpportunity] = f_arb.result() if f_arb is not None else []
                if exec_latency_blocked and arb:
                    arb = [
                        replace(opp, executable=False, execution_blocked_reason="high_rpc_latency")
                        for opp in arb
                    ]
                vaults = f_vaults.result()
                lst_depeg_arb = f_lst.result() if f_lst is not None else []
        else:
            chain = fetch_hyperevm_chain_health(http, rpc_url=selected_rpc_url)
            usdt0_eq_bps, usdt0_eq_src = fetch_cex_usdc_usdt_equilibrium_bps(http)
            chain = apply_usdt0_equilibrium(chain, usdt0_eq_bps, usdt0_eq_src)
            stable_peg_arb = (
                scan_stable_peg_sweep_opportunities(
                    http, rpc_url=selected_rpc_url, equilibrium_offset_bps=usdt0_eq_bps
                )
                if DEFAULT_HYPEREVM_POOLS
                else []
            )
            perps, spots = fetch_hypercore_markets(http, info_url=info_url)
            l1_oracles = fetch_hyperevm_l1_read_precompiles(http, perps, rpc_url=selected_rpc_url)
            exec_latency_blocked = chain.rpc_latency_ms > eff_max_latency_ms
            if chain.rpc_latency_ms > eff_obs_latency_ms:
                arb = []
                spot_arb_skipped_reason = "high_rpc_latency"
            else:
                arb = scan_hyperevm_vs_hypercore_arb(
                    http,
                    perps,
                    spots,
                    usdt0_per_usdc=chain.usdt0_per_usdc,
                    rpc_url=selected_rpc_url,
                )
                if exec_latency_blocked and arb:
                    arb = [
                        replace(opp, executable=False, execution_blocked_reason="high_rpc_latency")
                        for opp in arb
                    ]
                spot_arb_skipped_reason = "high_rpc_latency" if exec_latency_blocked else None
            basis = compute_spot_perp_basis(perps, spots)
            vaults = fetch_hl_vault_intelligence(http, info_url=info_url)
            ext = extract_extreme_funding_markets(perps)
            hype_px_scan = float((perps.get("HYPE") or {}).get("mark_px") or 0.0)
            lst_depeg_arb = (
                scan_lst_depeg_opportunities(
                    http,
                    hype_usd=hype_px_scan,
                    nav_anchor_ratio=lst_nav_anchor_ratio,
                    min_fallback_anchor_ratio=lst_min_fallback_anchor_ratio,
                    rpc_url=selected_rpc_url,
                )
                if hype_px_scan > 0.0
                else []
            )
        return HyperEVMDefiSnapshot(
            observed_at_ms=int(datetime.now(tz=timezone.utc).timestamp() * 1000),
            chain=chain,
            l1_read_oracles=l1_oracles,
            evm_arb=arb,
            spot_perp_basis=basis,
            vaults=vaults,
            extreme_funding=ext,
            spot_arb_skipped_reason=spot_arb_skipped_reason,
            stable_peg_arb=stable_peg_arb,
            lst_depeg_arb=lst_depeg_arb,
        )
    finally:
        if owns:
            http.close()


# --------------------------------------------------------------------------- Reporting


def format_hyperevm_defi_markdown(snap: HyperEVMDefiSnapshot) -> str:
    ts = datetime.fromtimestamp(snap.observed_at_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"# HyperEVM (Chain {snap.chain.chain_id}) & HyperCore On-Chain DeFi Скан v2 ({ts})",
        "",
        f"- **HyperEVM RPC:** блок `#{snap.chain.block_number:,}` · HyperCore L1 блок `#{snap.chain.l1_block_number:,}` · газ `{snap.chain.gas_price_gwei:.4f} Gwei` · задержка `{snap.chain.rpc_latency_ms:.0f} мс`",
        f"- **Ончейн-пег стейблов (`{snap.chain.stable_peg_source}`):** `1 USDC = {snap.chain.usdt0_per_usdc:.6f} USDT0` (дисконт USDT0: `{snap.chain.usdt0_peg_discount_bps:+.2f} б.п.`)",
    ]

    if snap.l1_read_oracles:
        lines += [
            "",
            "## 0. Нативные прекомпилы HyperEVM `L1Read` (`0x0806` markPx / `0x0807` oraclePx)",
            "",
            "| Монета | Asset Idx | `L1Read` Mark | `L1Read` Oracle | REST Mark | Дрейф |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for o in snap.l1_read_oracles:
            lines.append(
                f"| **{o.coin}** | {o.asset_index} | {o.l1read_mark_px:,.5g} | {o.l1read_oracle_px:,.5g} | "
                f"{o.rest_mark_px:,.5g} | {o.drift_bps:+.2f} б.п. |"
            )

    lines += [
        "",
        "## 1. Истинный (Peg-Adjusted) Арбитраж HyperCore ↔ HyperEVM + V3-глубина",
        "",
        "| DEX | Пул | Сырой спред | Peg-Adj спред | Комиссии | Net (0-clip) | Вирт. глубина | Slip $25k | Net ($25k) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in snap.evm_arb:
        flag = "🟢" if a.executable else "⚪"
        tot_fee = a.pool_fee_bps + a.core_fee_bps + a.stable_leg_fee_bps
        lines.append(
            f"| {a.dex} | **{a.label}** | {a.gross_spread_bps:+.2f} | {a.peg_adjusted_spread_bps:+.2f} | "
            f"{tot_fee:.1f} б.п. | {flag} **{a.net_arb_bps:+.2f} б.п.** | ${a.virtual_depth_usd/1e6:,.2f}M | "
            f"{a.slippage_25k_bps:.1f} б.п. | {a.net_arb_25k_bps:+.2f} б.п. |"
        )

    lines += [
        "",
        "## 2. HyperCore Spot ↔ Perp Cash-and-Carry базис",
        "",
        "| Spot | Perp | Spot Mid | Perp Mark | Базис (б.п.) | Фандинг APR | Объём Spot 24ч | OI Perp | Сигнал |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for b in snap.spot_perp_basis[:10]:
        lines.append(
            f"| **{b.spot_token}** | {b.perp_coin} | {b.spot_mid:,.5g} | {b.perp_mark:,.5g} | {b.basis_bps:+.2f} | "
            f"**{b.funding_apr_pct:+.1f}%** | ${b.spot_day_vol_usd/1e6:,.2f}M | ${b.perp_oi_usd/1e6:,.1f}M | {strategy_hint_label(b.strategy_hint)} |"
        )

    lines += [
        "",
        "## 3. HLP и дочерние стратегии / ликвидатор-волты",
        "",
        "| Волт | TVL ($) | APR | Позиций | Номинал ($) | Загрузка маржи |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for v in snap.vaults:
        lines.append(
            f"| **{v.name}** | ${v.tvl_usd/1e6:,.2f}M | **{v.apr_pct:+.2f}%** | {v.open_positions_count} | "
            f"${v.total_notional_usd/1e6:,.2f}M | {v.margin_utilization_pct:.1f}% |"
        )

    lines += [
        "",
        "## 4. Экстремальный фандинг и перекосы OI на HyperCore (OI ≥ $2M)",
        "",
        "| Монета | Цена | Фандинг / ч | Фандинг APR | Премия (б.п.) | OI ($) | Объём 24ч ($) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for e in snap.extreme_funding:
        lines.append(
            f"| **{e.coin}** | {e.mark_px:,.5g} | {e.funding_hourly_bps:+.3f} б.п. | **{e.funding_apr_pct:+.1f}%** | "
            f"{e.premium_bps:+.1f} | ${e.open_interest_usd/1e6:,.1f}M | ${e.day_vol_usd/1e6:,.1f}M |"
        )
    return "\n".join(lines) + "\n"


def format_hyperevm_defi_telegram_rich_html(snap: HyperEVMDefiSnapshot) -> str:
    """Plain-Russian Telegram Rich HTML summary (``sendRichMessage``) for HyperEVM v2 + HyperCore DeFi."""
    dt = datetime.fromtimestamp(snap.observed_at_ms / 1000, tz=timezone.utc)
    date_str = dt.strftime("%d.%m.%Y")
    time_str = dt.strftime("%H:%M UTC")
    hlp = snap.vaults[0] if snap.vaults else None
    hlp_txt = f"HLP TVL <b>${hlp.tvl_usd/1e6:,.1f}M</b> · APR <b>{hlp.apr_pct:+.1f}%</b>" if hlp else "HLP: —"
    exec_cnt = sum(1 for a in snap.evm_arb if a.executable)

    parts = [
        f"<h1>⛓️ HyperEVM v2 &amp; HyperCore DeFi · {html.escape(date_str)}</h1>",
        (
            f"<p><b>Сеть ({html.escape(time_str)}):</b> Chain {snap.chain.chain_id} · EVM #{snap.chain.block_number:,} · "
            f"L1 #{snap.chain.l1_block_number:,} · газ {snap.chain.gas_price_gwei:.3f} Gwei<br>"
            f"<b>Пег USDT0/USDC:</b> {snap.chain.usdt0_per_usdc:.5f} ({snap.chain.usdt0_peg_discount_bps:+.1f} б.п.) · "
            f"{hlp_txt} · чистых арб-сигналов: <b>{exec_cnt}</b></p>"
        ),
    ]

    if snap.evm_arb:
        rows = [
            "<tr>"
            '<th align="left">Пул HyperEVM</th>'
            '<th align="right">Peg-Adj</th>'
            '<th align="right">Чистый</th>'
            '<th align="right">Slip $25k</th>'
            "</tr>"
        ]
        for a in snap.evm_arb[:6]:
            dot = "🟢" if a.executable else "⚪"
            rows.append(
                "<tr>"
                f'<td align="left"><b>{html.escape(a.label)}</b> ({html.escape(a.dex)})</td>'
                f'<td align="right">{a.peg_adjusted_spread_bps:+.1f} б.п.</td>'
                f'<td align="right">{dot} {a.net_arb_bps:+.1f} б.п.</td>'
                f'<td align="right">{a.slippage_25k_bps:.1f} б.п.</td>'
                "</tr>"
            )
        parts.append('<table bordered striped>' + "".join(rows) + "</table>")

    parts.append("<footer>Read-only аудит: HyperEVM V3 (peg-adj + depth) + L1Read precompiles + HyperCore + HLP</footer>")
    return "".join(parts)
