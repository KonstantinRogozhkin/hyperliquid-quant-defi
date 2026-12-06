"""Hyperliquid Testnet ALO (post-only) execution engine with reconciliation and kill-switch.

Safety contract:
* Hard-pinned to ``https://api.hyperliquid-testnet.xyz`` (never targets mainnet).
* Defaults to dry-run; live Testnet order submission requires explicit ``execute=True``
  plus ``HL_TESTNET_PRIVATE_KEY`` and ``HL_TESTNET_ACCOUNT_ADDRESS``.
* Enforces Hyperliquid's exact perp price/size rounding (5 significant figures,
  ``max_decimals = 6 - szDecimals``), child-order slicing, position reconciliation,
  and pre-trade kill-switch gates.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import fcntl
import html
import json
import logging
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterable, Iterator, Protocol, Sequence

import httpx

_logger = logging.getLogger(__name__)

TESTNET_API_URL = "https://api.hyperliquid-testnet.xyz"
TESTNET_INFO_URL = f"{TESTNET_API_URL}/info"


@dataclass(frozen=True, slots=True)
class AssetSpec:
    coin: str
    sz_decimals: int
    max_leverage: int
    only_isolated: bool = False
    margin_mode: str = "normal"
    growth_mode: bool = False


LIQUID_MAJOR_COINS = frozenset({"BTC", "ETH", "SOL", "HYPE"})
DEFAULT_TESTNET_BLOCKED_COINS: tuple[str, ...] = (
    "WLFI",
    "SKY",
    "PONS",
    "VVV",
    "TRUMP",
    "XMR",
    "LIT",
    "INJ",
)
DEFAULT_TESTNET_LIQUID_ALLOWLIST: tuple[str, ...] = (
    "BTC",
    "ETH",
    "SOL",
    "HYPE",
    "ARB",
    "OP",
    "SUI",
    "AVAX",
)
DEFAULT_TESTNET_MAX_ENTRY_SPREAD_BPS = 15.0
DEFAULT_TESTNET_MIN_TOP5_DEPTH_USD = 5_000.0
DEFAULT_MIN_PERPS_EQUITY_USD = 50.0
DEFAULT_SPOT_USDC_BUFFER_USD = 10.0


@dataclass(frozen=True, slots=True)
class SubAccountRegistry:
    """Maps strategy sleeves to isolated Hyperliquid Testnet sub-account/agent addresses."""

    sleeve_addresses: dict[str, str]
    api_url: str = TESTNET_API_URL

    def __post_init__(self) -> None:
        if self.api_url != TESTNET_API_URL:
            raise ValueError(f"SubAccountRegistry is hard-pinned to {TESTNET_API_URL}")
        seen: dict[str, str] = {}
        for sleeve_id, raw_addr in self.sleeve_addresses.items():
            addr = str(raw_addr or "").strip()
            if not (addr.startswith("0x") and len(addr) == 42 and all(ch in "0123456789abcdefABCDEF" for ch in addr[2:])):
                raise ValueError(f"Invalid EVM address for sleeve {sleeve_id!r}: {raw_addr!r}")
            low = addr.lower()
            if low in seen and seen[low] != sleeve_id:
                raise ValueError(f"Duplicate sub-account address {addr} shared between {seen[low]} and {sleeve_id}")
            seen[low] = sleeve_id

    @classmethod
    def from_env(cls, env_var: str = "HL_TESTNET_SUBACCOUNTS_JSON") -> "SubAccountRegistry":
        raw = os.environ.get(env_var, "").strip()
        if not raw:
            return cls(sleeve_addresses={})
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError(f"{env_var} must be a JSON object mapping sleeve_id -> 0x address")
        return cls(sleeve_addresses={str(k): str(v) for k, v in parsed.items()})

    def address_for(self, sleeve_id: str) -> str | None:
        return self.sleeve_addresses.get(sleeve_id)


@dataclass(frozen=True, slots=True)
class RiskLimits:
    max_gross_leverage: float = 1.5
    max_single_coin_weight: float = 0.25
    max_drawdown_pct: float = 5.0
    # Cumulative loss floor vs net external capital (deposits - withdrawals). Unlike the HWM
    # drawdown gate it is never re-anchored after a flatten cooldown, so repeated 5% drawdown
    # episodes cannot compound into an unbounded loss; re-arming needs an operator (raise the
    # limit or add capital). ``0`` disables the floor.
    max_capital_loss_pct: float = 10.0
    min_free_margin_pct: float = 20.0
    max_stale_feed_sec: float = 30.0
    max_child_usd: float = 1_000.0
    min_order_usd: float = 15.0  # HL minimum notional is ~$10
    allow_only_isolated: bool = False
    default_isolated_leverage: int = 2
    default_cross_leverage: int = 3
    avoid_pre_settlement_neg_funding: bool = True
    neg_funding_apr_threshold: float = -25.0
    pre_settlement_window_min: int = 5
    max_unquoted_coin_fraction: float = 0.35
    # Kill-switch de-risking: on account-risk violations (drawdown, margin, gross, coin cap) keep
    # submitting reduce-only orders instead of freezing the book; on a drawdown breach flatten all.
    derisk_on_kill_switch: bool = True
    flatten_on_drawdown: bool = True
    # Close positions on coins without a two-sided Testnet book with reduce-only ALO orders priced
    # off the oracle (or the surviving book side) instead of leaving them unmanaged forever.
    unwind_unquoted_orphans: bool = True
    # Do not OPEN exposure where the thin Testnet book mid deviates from the oracle by more than
    # this (reduce-only orders are still allowed): joining a dislocated book buys the dislocation.
    max_entry_oracle_dev_pct: float = 1.0
    # Optional tiered oracle band (%) for LIQUID_MAJOR_COINS only (e.g. 0.35% on BTC/ETH/SOL/HYPE
    # while keeping 0.15% strict on non-major alts; 0.0 falls back to max_entry_oracle_dev_pct).
    max_major_entry_oracle_dev_pct: float = 0.0
    # Thin-book entry spread & top-5 L2 depth guards (prevent entering empty/gapped Testnet alts like WLFI).
    max_entry_spread_bps: float = DEFAULT_TESTNET_MAX_ENTRY_SPREAD_BPS
    min_entry_top5_depth_usd: float = DEFAULT_TESTNET_MIN_TOP5_DEPTH_USD
    min_entry_depth_order_mult: float = 5.0
    # Optional tighter weight cap for non-major altcoins (0 falls back to max_single_coin_weight).
    max_alt_coin_weight: float = 0.0
    # Passive ALO price collar around oracle on reduce-only closes when free margin is healthy.
    max_exit_oracle_collar_pct: float = 3.0
    # Optional allowlist for position-increasing entries (empty = allow all; reduce-only closes always permitted).
    allowed_entry_coins: tuple[str, ...] = ()
    # Denylisted coins that must never be opened (reduce-only unwinds of existing positions remain allowed).
    blocked_coins: tuple[str, ...] = ()
    # Toxic-asset pre-trade entry filters (0 disables each individual filter).
    max_abs_funding_apr_pct: float = 0.0
    max_abs_premium_bps: float = 0.0
    min_entry_day_vol_usd: float = 0.0
    min_entry_oi_usd: float = 0.0
    # Per-coin unrealized loss stop-loss as % of account equity (0 disables).
    max_coin_unrealized_loss_pct_equity: float = 1.5
    # Cooldown hours blocking re-entry on a coin after its per-coin stop-loss triggers (0 disables).
    coin_stop_loss_cooldown_hours: float = 24.0
    # Pre-trade neutrality gate (EXEC-10): max post-trade net delta as % of perp equity.
    max_post_trade_net_delta_pct: float = 10.0
    # Hourly funding settlement ALO blackout (59:30-00:30 UTC) & empirical kappa ALO pricing.
    block_settlement_alo_blackout: bool = False
    settlement_blackout_sec: int = 30
    use_kappa_alo_offset: bool = False
    # Max active non-zero target coins (0 = unlimited for legacy tests).
    max_active_coins: int = 0
    # Enforce 100% paper/live universe parity when paper_universe is supplied.
    enforce_paper_universe_parity: bool = False
    # Sequential two-leg ALO entry state machine: submit less-liquid leg first, confirm fill
    # within ``two_leg_first_leg_timeout_s``, and only then submit opposing liquid leg sized
    # to the actual confirmed fill (cancelling unfilled first leg with zero orphan delta).
    two_leg_sequential_mode: bool = False
    two_leg_first_leg_timeout_s: float = 12.0
    two_leg_second_leg_timeout_s: float = 0.0
    leg_chase_mid_shift_bps: float = 5.0
    # Controlled IOC crossing slippage collar (bps) for leg-chase, reduce-only unwind, and
    # residual beta fallback hedges (always clamped by oracle deviation / exit collar bounds).
    ioc_chase_slippage_bps: float = 5.0
    max_ioc_slippage_bps: float = 15.0

    @classmethod
    def strict_testnet_alo(cls, **overrides: Any) -> "RiskLimits":
        """Lever 9B preset: |mid - oracle| < 15 bps, >= $5k L2 depth, 100% paper/live universe parity."""
        defaults: dict[str, Any] = {
            "max_entry_oracle_dev_pct": 0.15,
            "max_entry_spread_bps": DEFAULT_TESTNET_MAX_ENTRY_SPREAD_BPS,
            "min_entry_top5_depth_usd": DEFAULT_TESTNET_MIN_TOP5_DEPTH_USD,
            "min_entry_depth_order_mult": 5.0,
            "enforce_paper_universe_parity": True,
            "blocked_coins": DEFAULT_TESTNET_BLOCKED_COINS,
        }
        defaults.update(overrides)
        return cls(**defaults)

    def coin_weight_cap(self, coin: str) -> float:
        base_cap = float(self.max_single_coin_weight)
        alt_cap = float(self.max_alt_coin_weight)
        if alt_cap > 0.0 and str(coin or "").strip().upper() not in LIQUID_MAJOR_COINS:
            return min(base_cap, alt_cap) if base_cap > 0.0 else alt_cap
        return base_cap


# Kill-switch reasons caused by untrustworthy inputs: no BBO-based rebalancing on them (fail-closed).
DATA_INTEGRITY_VIOLATIONS = ("non_finite", "zero_or_negative_equity", "stale_feed", "missing_quote")
# Subset that makes the account snapshot itself untrustworthy: nothing at all is submitted. A pure
# ``missing_quote`` feed gap still allows reduce-only oracle-priced unwinds of orphan positions.
HARD_DATA_VIOLATIONS = ("non_finite", "zero_or_negative_equity", "stale_feed")
# Kill-switch reasons describing account risk: block new exposure but keep reducing it.
ACCOUNT_RISK_VIOLATIONS = ("drawdown_limit", "capital_floor", "low_free_margin", "gross_leverage", "coin_cap")
# Account-risk reasons that flatten every position (``limits.flatten_on_drawdown``).
FLATTEN_VIOLATIONS = ("drawdown_limit", "capital_floor")


def safe_int(raw: Any) -> int | None:
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def classify_violations(violations: list[str]) -> tuple[bool, bool, bool]:
    """Return ``(data_integrity, account_risk, drawdown)`` flags for kill-switch reasons."""
    data_integrity = any(v.startswith(DATA_INTEGRITY_VIOLATIONS) for v in violations)
    account_risk = any(v.startswith(ACCOUNT_RISK_VIOLATIONS) for v in violations)
    drawdown = any(v.startswith("drawdown_limit") for v in violations)
    return data_integrity, account_risk, drawdown


@dataclass(frozen=True, slots=True)
class AccountSnapshot:
    equity_usd: float
    free_margin_usd: float
    positions_sz: dict[str, float]  # signed base-asset size (+long, -short)
    open_orders: list[dict[str, Any]]
    observed_at_ms: int
    position_leverage: dict[str, tuple[str, int]] = field(default_factory=dict)
    # Signed USD mark value per held coin (+long, -short) from clearinghouseState, so unquoted
    # orphan positions are still counted in gross leverage and dollar-neutrality checks.
    position_notional_usd: dict[str, float] = field(default_factory=dict)
    # Per-coin average entry price and exchange-reported (mark-based) unrealized PnL, used by the
    # read-only risk probe to re-price positions at the oracle on thin Testnet books.
    position_entry_px: dict[str, float] = field(default_factory=dict)
    position_unrealized_pnl_usd: dict[str, float] = field(default_factory=dict)
    perps_equity_usd: float | None = None
    is_unified: bool = True
    spot_usdc_usd: float = 0.0
    spot_usdc_hold_usd: float = 0.0


def effective_perp_equity_usd(account: AccountSnapshot) -> float:
    """Collateral backing Hyperliquid Perps (`perps_equity_usd` on Standard Accounts, `equity_usd` on Unified)."""
    if not account.is_unified and account.perps_equity_usd is not None:
        return float(account.perps_equity_usd)
    return float(account.equity_usd)


def diagnose_spot_to_perp_collateral(
    account: AccountSnapshot,
    *,
    min_perps_equity_usd: float = DEFAULT_MIN_PERPS_EQUITY_USD,
    spot_buffer_usd: float = DEFAULT_SPOT_USDC_BUFFER_USD,
) -> dict[str, Any]:
    """Detect Standard-Account idle-capital deadlock where funds sit in Spot USDC with empty Perps equity."""
    perps_eq = effective_perp_equity_usd(account)
    perps_eq_clean = float(perps_eq) if math.isfinite(perps_eq) else 0.0
    spot_total = max(0.0, float(account.spot_usdc_usd or 0.0)) if math.isfinite(float(account.spot_usdc_usd or 0.0)) else 0.0
    spot_hold = max(0.0, float(account.spot_usdc_hold_usd or 0.0)) if math.isfinite(float(account.spot_usdc_hold_usd or 0.0)) else 0.0
    avail_spot = max(0.0, spot_total - spot_hold)
    min_req = max(0.0, float(min_perps_equity_usd)) if math.isfinite(min_perps_equity_usd) else DEFAULT_MIN_PERPS_EQUITY_USD
    buf = max(0.0, float(spot_buffer_usd)) if math.isfinite(spot_buffer_usd) else DEFAULT_SPOT_USDC_BUFFER_USD
    transfer_needed = bool((not account.is_unified) and perps_eq_clean < min_req and avail_spot > 0.0)
    rec_transfer = math.floor(max(0.0, avail_spot - buf) * 100.0 + 1e-9) / 100.0 if transfer_needed else 0.0
    return {
        "is_unified": bool(account.is_unified),
        "perps_equity_usd": round(perps_eq_clean, 6),
        "min_perps_equity_usd": round(min_req, 2),
        "spot_usdc_usd": round(spot_total, 6),
        "spot_usdc_hold_usd": round(spot_hold, 6),
        "available_spot_usdc_usd": round(avail_spot, 6),
        "spot_buffer_usd": round(buf, 2),
        "recommended_transfer_usd": round(rec_transfer, 2),
        "spot_to_perp_transfer_needed": transfer_needed,
    }


def account_gross_notional_usd(
    account: AccountSnapshot,
    reference_px: dict[str, float] | None = None,
    bbo: dict[str, tuple[float, float, int]] | None = None,
) -> float:
    """Total absolute USD notional across all non-zero open Perp positions."""
    refs = reference_px or {}
    quotes = bbo or {}
    total = 0.0
    for coin, raw_sz in account.positions_sz.items():
        sz = float(raw_sz or 0.0)
        if abs(sz) <= 1e-12:
            continue
        ntl = abs(float(account.position_notional_usd.get(coin, 0.0) or 0.0))
        if ntl <= 0.0:
            if coin in quotes:
                ntl = abs(sz) * 0.5 * (quotes[coin][0] + quotes[coin][1])
            elif coin in refs and math.isfinite(float(refs[coin])) and float(refs[coin]) > 0:
                ntl = abs(sz) * float(refs[coin])
        total += ntl
    return total


@dataclass(frozen=True, slots=True)
class PlannedOrder:
    coin: str
    side: str  # "buy" or "sell"
    limit_px: float
    sz: float
    notional_usd: float
    tif: str = "Alo"  # Post-only Add-Liquidity-Only
    reduce_only: bool = False
    child_index: int = 0
    recommended_pause_sec: float = 0.0
    est_concave_impact_bps: float = 0.0
    cloid: str | None = None

    def to_dict(self) -> dict[str, Any]:
        doc = asdict(self)
        if self.cloid is None:
            doc.pop("cloid", None)
        return doc


def compute_resilience_child_slice_plan(
    delta_usd: float,
    top5_depth_usd: float,
    *,
    replenishment_half_life_sec: float = 2.0,
    base_max_child_usd: float = 1_000.0,
    min_order_usd: float = 15.0,
    sigma_bps: float = 15.0,
    eta: float = 0.5,
) -> tuple[float, float, float]:
    """Compute depth-adaptive child slice cap, inter-slice replenishment pause, and concave impact (bps).

    Follows De Carvalho et al. (2026) trading under market resistance and concave impact:
    limits each child slice to at most 20% of visible top-5 L2 depth (floored at ``min_order_usd``)
    and paces multi-slice sequences by ``0.75 * replenishment_half_life_sec`` so book liquidity
    recovers between slices.
    """
    d_usd = max(0.0, float(delta_usd)) if math.isfinite(delta_usd) else 0.0
    depth = max(0.0, float(top5_depth_usd)) if math.isfinite(top5_depth_usd) else 0.0
    floor_usd = max(1.0, float(min_order_usd))
    cap_usd = max(floor_usd, float(base_max_child_usd))
    if depth > 0.0:
        adaptive_cap = max(floor_usd, min(cap_usd, 0.20 * depth))
    else:
        adaptive_cap = cap_usd
    n_est = max(1, int(math.ceil(d_usd / max(adaptive_cap, 1.0)))) if d_usd > 0.0 else 1
    slice_usd = d_usd / n_est if d_usd > 0.0 else 0.0
    pause_sec = round(0.75 * max(0.0, float(replenishment_half_life_sec)), 3) if n_est > 1 else 0.0
    eff_eta = min(0.85, max(0.35, float(eta)))
    if slice_usd > 0.0 and depth > 0.0:
        impact_bps = round(max(0.0, float(sigma_bps)) * ((slice_usd / depth) ** eff_eta), 3)
    else:
        impact_bps = 0.0
    return round(adaptive_cap, 2), pause_sec, impact_bps


class ExchangeAdapter(Protocol):
    def place_alo_order(self, order: PlannedOrder) -> dict[str, Any]: ...
    def place_ioc_order(self, order: PlannedOrder) -> dict[str, Any]: ...
    def cancel_all_open_orders(self, open_orders: list[dict[str, Any]]) -> list[dict[str, Any]]: ...
    def set_leverage(self, coin: str, leverage: int, *, is_cross: bool) -> dict[str, Any]: ...


# --------------------------------------------------------------------------- Hyperliquid precision rules


_POW10: tuple[float, ...] = (1.0, 10.0, 100.0, 1_000.0, 10_000.0, 100_000.0, 1_000_000.0)


def round_hl_price(px: float, sz_decimals: int, *, side: str = "buy") -> float:
    """Round price to Hyperliquid perp precision: <=5 significant figures and <= 6 - szDecimals decimals.

    For post-only safety, buys round down (never cross ask) and sells round up (never cross bid).
    """
    if not math.isfinite(px) or px <= 0.0:
        raise ValueError(f"invalid price {px}")
    max_dec = 6 - int(sz_decimals)
    if max_dec < 0:
        max_dec = 0
    if px >= 100_000.0:
        # Integer prices are always allowed regardless of sig figs
        return float(math.floor(px) if side == "buy" else math.ceil(px))
    magnitude = math.floor(math.log10(px))
    sig_dec = 4 - magnitude  # 5 significant digits total
    if sig_dec < 0:
        sig_dec = 0
    decimals = max_dec if max_dec < sig_dec else sig_dec
    factor = _POW10[decimals] if decimals <= 6 else 10.0**decimals
    if side == "buy":
        rounded = math.floor(px * factor + 1e-12) / factor
        if rounded <= 0.0:
            raise ValueError(f"price {px} rounds to 0 at sz_decimals={sz_decimals}")
        return rounded
    return math.ceil(px * factor - 1e-12) / factor


def round_hl_size(sz: float, sz_decimals: int) -> float:
    """Round base-asset size down to ``sz_decimals`` decimal places."""
    if not math.isfinite(sz) or sz <= 0.0:
        return 0.0
    sz_d = int(sz_decimals)
    factor = _POW10[sz_d] if 0 <= sz_d <= 6 else 10.0**sz_d
    return math.floor(sz * factor + 1e-12) / factor


def _round_hl_ioc_price(px: float, sz_decimals: int, *, side: str = "buy") -> float:
    """Round an IOC crossing price to Hyperliquid precision aggressively (ceil for buy, floor for sell)."""
    # ``round_hl_price`` uses floor for buy and ceil for sell (post-only safe). Inverting the
    # rounding direction lets IOC orders cross the target tick instead of backing away passively.
    return round_hl_price(px, sz_decimals, side=("sell" if side == "buy" else "buy"))


def _ioc_cross_price(
    side: str,
    bid: float,
    ask: float,
    sz_decimals: int,
    *,
    collar_bps: float = 5.0,
    ref_px: float = 0.0,
    max_oracle_dev_pct: float = 0.0,
) -> float:
    """Compute an aggressive, oracle-bounded IOC limit price with controlled slippage collar."""
    eff_bps = max(0.0, float(collar_bps)) if math.isfinite(float(collar_bps)) else 0.0
    if side == "buy":
        base_px = float(ask)
        raw_px = base_px * (1.0 + eff_bps / 10_000.0)
        if ref_px > 0.0 and math.isfinite(ref_px) and max_oracle_dev_pct > 0.0:
            oracle_cap = ref_px * (1.0 + float(max_oracle_dev_pct) / 100.0)
            if oracle_cap >= base_px:
                raw_px = min(raw_px, oracle_cap)
            else:
                raw_px = base_px
    else:
        base_px = float(bid)
        raw_px = base_px * max(0.01, 1.0 - eff_bps / 10_000.0)
        if ref_px > 0.0 and math.isfinite(ref_px) and max_oracle_dev_pct > 0.0:
            oracle_floor = ref_px * max(0.01, 1.0 - float(max_oracle_dev_pct) / 100.0)
            if oracle_floor <= base_px:
                raw_px = max(raw_px, oracle_floor)
            else:
                raw_px = base_px
    return _round_hl_ioc_price(raw_px, sz_decimals, side=side)


# --------------------------------------------------------------------------- Testnet public readers


def _post_testnet_info(
    client: httpx.Client,
    payload: dict[str, Any],
    *,
    max_attempts: int = 3,
    retry_delay_s: float = 0.05,
) -> httpx.Response:
    """POST to Hyperliquid Testnet ``/info`` with bounded retry on HTTP 429 / 5xx / transport errors."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = client.post(TESTNET_INFO_URL, json=payload)
            status_code = int(getattr(resp, "status_code", 200))
            if status_code == 429 or status_code >= 500:
                if attempt < max_attempts:
                    time.sleep(retry_delay_s * attempt)
                    continue
            resp.raise_for_status()
            return resp
        except httpx.HTTPError as exc:
            if (
                isinstance(exc, httpx.HTTPStatusError)
                and 400 <= exc.response.status_code < 500
                and exc.response.status_code != 429
            ):
                raise
            last_exc = exc
            if attempt < max_attempts:
                time.sleep(retry_delay_s * attempt)
    assert last_exc is not None
    raise last_exc


def fetch_testnet_meta(client: httpx.Client) -> dict[str, AssetSpec]:
    resp = _post_testnet_info(client, {"type": "meta"})
    universe = (resp.json() or {}).get("universe") or []
    out: dict[str, AssetSpec] = {}
    for item in universe:
        if item.get("isDelisted"):
            continue
        name = str(item.get("name") or "").strip()
        if name:
            margin_mode = str(item.get("marginMode") or ("onlyIsolated" if item.get("onlyIsolated") else "normal"))
            only_isolated = bool(item.get("onlyIsolated", False) or margin_mode in {"strictIsolated", "noCross", "onlyIsolated"})
            raw_gm = item.get("growthMode")
            growth_mode = raw_gm is True or str(raw_gm or "").strip().lower() in {"enabled", "true", "1"}
            out[name] = AssetSpec(
                coin=name,
                sz_decimals=int(item.get("szDecimals", 2)),
                max_leverage=int(item.get("maxLeverage", 10)),
                only_isolated=only_isolated,
                margin_mode=margin_mode,
                growth_mode=growth_mode,
            )
    return out


BookTop = tuple[float | None, float | None, int]
BookDepthUSD = tuple[float, float]


def _top_n_depth_usd(side_levels: Any, n: int = 5) -> float:
    if not isinstance(side_levels, list):
        return 0.0
    total = 0.0
    for lv in side_levels[: max(1, int(n))]:
        if not isinstance(lv, dict):
            continue
        try:
            px = float(lv.get("px", 0.0) or 0.0)
            sz = float(lv.get("sz", 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        if math.isfinite(px) and px > 0 and math.isfinite(sz) and sz > 0:
            total += px * sz
    return total


def _level_px(side: Any) -> float | None:
    if not (isinstance(side, list) and side and isinstance(side[0], dict)):
        return None
    try:
        px = float(side[0].get("px"))
    except (TypeError, ValueError):
        return None
    return px if math.isfinite(px) and px > 0 else None


def strip_own_orders_from_l2_levels(
    levels: Any,
    open_orders: list[dict[str, Any]] | None,
    coin: str,
) -> list[list[dict[str, Any]]]:
    """Subtract our own resting orders on ``coin`` from Hyperliquid ``l2Book`` ``[bids, asks]``.

    Prevents a resting orphan-unwind ALO order we placed on an empty side from making a 1-sided
    book appear 2-sided on the next cycle (which would cancel the order and oscillate).
    """
    if not (isinstance(levels, list) and len(levels) == 2):
        return [[], []]
    raw_bids = [lv for lv in (levels[0] or []) if isinstance(lv, dict)]
    raw_asks = [lv for lv in (levels[1] or []) if isinstance(lv, dict)]
    if not open_orders:
        return [raw_bids, raw_asks]

    own_by_side: tuple[list[tuple[float, float]], list[tuple[float, float]]] = ([], [])
    for oo in open_orders:
        if not isinstance(oo, dict) or oo.get("isTrigger") is True or str(oo.get("coin") or "").strip() != coin:
            continue
        side_raw = str(oo.get("side") or "").strip().upper()
        if side_raw in {"B", "BUY"}:
            s_idx = 0
        elif side_raw in {"A", "S", "SELL"}:
            s_idx = 1
        else:
            continue
        raw_px = oo.get("limitPx", oo.get("px", oo.get("limit_px")))
        raw_sz = oo.get("sz", oo.get("origSz"))
        try:
            px_val = float(raw_px)  # type: ignore[arg-type]
            sz_val = float(raw_sz)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if math.isfinite(px_val) and px_val > 0 and math.isfinite(sz_val) and sz_val > 0:
            own_by_side[s_idx].append((px_val, sz_val))

    if not own_by_side[0] and not own_by_side[1]:
        return [raw_bids, raw_asks]

    cleaned: list[list[dict[str, Any]]] = [[], []]
    for s_idx, side_levels in enumerate((raw_bids, raw_asks)):
        own_list = own_by_side[s_idx]
        if not own_list:
            cleaned[s_idx] = side_levels
            continue
        for lv in side_levels:
            try:
                lv_px = float(lv.get("px"))  # type: ignore[arg-type]
                lv_sz = float(lv.get("sz", 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(lv_px) and lv_px > 0 and math.isfinite(lv_sz) and lv_sz > 0):
                continue
            lv_n = safe_int(lv.get("n")) if "n" in lv else None
            tol = max(1e-9, 1e-6 * lv_px)
            matched_sz = 0.0
            matched_n = 0
            for oo_px, oo_sz in own_list:
                if abs(oo_px - lv_px) <= tol:
                    matched_sz += oo_sz
                    matched_n += 1
            if matched_n == 0:
                cleaned[s_idx].append(lv)
                continue
            rem_sz = lv_sz - matched_sz
            rem_n = (lv_n - matched_n) if lv_n is not None else None
            if rem_sz <= max(1e-9, 1e-6 * lv_sz) or (rem_n is not None and rem_n <= 0):
                continue
            upd = dict(lv)
            upd["sz"] = f"{rem_sz:.10g}"
            if rem_n is not None:
                upd["n"] = rem_n
            cleaned[s_idx].append(upd)
    return cleaned


def fetch_testnet_book_tops_and_depth(
    client: httpx.Client,
    coins: list[str],
    *,
    open_orders: list[dict[str, Any]] | None = None,
    depth_levels: int = 5,
) -> tuple[dict[str, BookTop], dict[str, BookDepthUSD]]:
    """Return ``(book_tops, book_depth_usd)`` from one ``l2Book`` call per coin.

    ``book_depth_usd[coin]`` holds ``(top_n_bid_usd, top_n_ask_usd)`` after stripping our own
    resting orders so thin-book entry filters see genuine Resting counterparty liquidity.
    """
    out: dict[str, BookTop] = {}
    depths: dict[str, BookDepthUSD] = {}
    for coin in sorted(set(coins)):
        resp = _post_testnet_info(client, {"type": "l2Book", "coin": coin})
        book = resp.json()
        levels = book.get("levels") if isinstance(book, dict) else None
        if not (isinstance(levels, list) and len(levels) == 2):
            out[coin] = (None, None, 0)
            depths[coin] = (0.0, 0.0)
            continue
        eff_levels = strip_own_orders_from_l2_levels(levels, open_orders, coin) if open_orders else levels
        # Exchange-side book time, so the stale-feed gate measures real quote age.
        book_ms = book.get("time")
        observed_ms = int(book_ms) if isinstance(book_ms, (int, float)) and book_ms > 0 else int(time.time() * 1000)
        out[coin] = (_level_px(eff_levels[0]), _level_px(eff_levels[1]), observed_ms)
        depths[coin] = (_top_n_depth_usd(eff_levels[0], depth_levels), _top_n_depth_usd(eff_levels[1], depth_levels))
    return out, depths


def fetch_testnet_book_tops(
    client: httpx.Client,
    coins: list[str],
    *,
    open_orders: list[dict[str, Any]] | None = None,
) -> dict[str, BookTop]:
    """Return ``{coin: (best_bid | None, best_ask | None, observed_ms)}`` including one-sided books.

    A well-formed but empty/one-sided book (routine on thin Testnet alts) keeps a positive
    ``observed_ms``; a malformed response is marked ``observed_ms == 0`` so callers can tell a
    genuine feed failure apart from an illiquid market. When ``open_orders`` is supplied, our own
    resting liquidity is stripped first so a self-quote never fakes a two-sided book.
    """
    return fetch_testnet_book_tops_and_depth(client, coins, open_orders=open_orders)[0]


def two_sided_bbo(tops: dict[str, BookTop]) -> dict[str, tuple[float, float, int]]:
    """Keep only coins with a valid two-sided book: ``{coin: (bid, ask, observed_ms)}``."""
    out: dict[str, tuple[float, float, int]] = {}
    for coin, (bid, ask, ms) in tops.items():
        if bid is not None and ask is not None and ask >= bid > 0:
            out[coin] = (bid, ask, ms)
    return out


def fetch_testnet_bbo(client: httpx.Client, coins: list[str]) -> dict[str, tuple[float, float, int]]:
    """Return ``{coin: (best_bid, best_ask, observed_ms)}`` from Hyperliquid Testnet ``l2Book``."""
    return two_sided_bbo(fetch_testnet_book_tops(client, coins))


def fetch_testnet_account(client: httpx.Client, account_address: str) -> AccountSnapshot:
    """Read live Hyperliquid Testnet clearinghouse state & open orders (read-only)."""
    st_resp = _post_testnet_info(client, {"type": "clearinghouseState", "user": account_address})
    st = st_resp.json() or {}
    margin = st.get("marginSummary") or {}
    perps_eq = float(margin.get("accountValue", 0.0))
    used_margin = float(margin.get("totalMarginUsed", 0.0))
    withdrawable = float(st.get("withdrawable", 0.0))
    equity = perps_eq
    perps_equity = perps_eq
    free_margin = max(0.0, perps_eq - used_margin)

    positions_sz: dict[str, float] = {}
    position_leverage: dict[str, tuple[str, int]] = {}
    position_notional_usd: dict[str, float] = {}
    position_entry_px: dict[str, float] = {}
    position_unrealized_pnl_usd: dict[str, float] = {}
    for entry in st.get("assetPositions") or []:
        pos = entry.get("position") or {}
        coin = str(pos.get("coin") or "").strip()
        szi = float(pos.get("szi", 0.0))
        if coin and abs(szi) > 1e-12:
            positions_sz[coin] = szi
            pos_val = abs(float(pos.get("positionValue", 0.0) or 0.0))
            if pos_val <= 0.0:
                pos_val = abs(szi) * abs(float(pos.get("entryPx", 0.0) or 0.0))
            if pos_val > 0.0:
                position_notional_usd[coin] = math.copysign(pos_val, szi)
            entry_px = float(pos.get("entryPx", 0.0) or 0.0)
            if math.isfinite(entry_px) and entry_px > 0.0:
                position_entry_px[coin] = entry_px
            upnl = float(pos.get("unrealizedPnl", 0.0) or 0.0)
            if math.isfinite(upnl):
                position_unrealized_pnl_usd[coin] = upnl
            lev = pos.get("leverage") if isinstance(pos.get("leverage"), dict) else {}
            if lev:
                position_leverage[coin] = (str(lev.get("type", "cross")), int(float(lev.get("value", 1))))

    # Hyperliquid Unified Account keeps settled + live equity inside ``spot.USDC.total``
    # (verified 1:1 against ``portfolio.accountValueHistory``) with locked perp margin
    # and open-order holds inside ``spot.USDC.hold``; avoid double-counting perps_eq.
    abstraction = ""
    try:
        ua_resp = _post_testnet_info(client, {"type": "userAbstraction", "user": account_address})
        ua_val = ua_resp.json()
        if isinstance(ua_val, str):
            abstraction = ua_val
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code not in {400, 404, 422}:
            raise
    except ValueError:
        abstraction = ""

    spot_resp = _post_testnet_info(client, {"type": "spotClearinghouseState", "user": account_address})
    spot_payload = spot_resp.json()
    spot_balances = (spot_payload.get("balances") or []) if isinstance(spot_payload, dict) else []
    is_unified_acct = abstraction in {"unifiedAccount", "portfolioMargin"} if abstraction else False
    usd_spot_stables = {"USDH", "USDE", "USDT", "USDT0"}
    non_usdc_coins = [
        str(b.get("coin") or "").strip()
        for b in spot_balances
        if isinstance(b, dict)
        and str(b.get("coin") or "").strip() not in {"", "USDC"}
        and float(b.get("total", 0.0) or 0.0) > 1e-12
    ]
    spot_px_by_coin: dict[str, float] = {s: 1.0 for s in usd_spot_stables}
    if non_usdc_coins:
        try:
            sm_resp = _post_testnet_info(client, {"type": "spotMetaAndAssetCtxs"})
            sm_val = sm_resp.json()
            if isinstance(sm_val, list) and len(sm_val) == 2 and isinstance(sm_val[0], dict):
                tokens = sm_val[0].get("tokens") or []
                u_pairs = sm_val[0].get("universe") or []
                s_ctxs = sm_val[1] or []
                tok_idx_to_name = {
                    int(t["index"]): str(t.get("name") or "").strip()
                    for t in tokens
                    if isinstance(t, dict) and t.get("index") is not None
                }
                s_ctx_by_coin = {
                    str(c.get("coin") or "").strip(): c
                    for c in s_ctxs
                    if isinstance(c, dict) and str(c.get("coin") or "").strip()
                }
                for pair_u in u_pairs:
                    if not isinstance(pair_u, dict):
                        continue
                    s_ctx = s_ctx_by_coin.get(str(pair_u.get("name") or "").strip())
                    if not isinstance(s_ctx, dict):
                        continue
                    p_toks = pair_u.get("tokens") or []
                    if len(p_toks) == 2 and int(p_toks[1]) == 0:  # quoted in USDC (token 0)
                        b_name = tok_idx_to_name.get(int(p_toks[0]), "")
                        m_px = float(s_ctx.get("midPx") or s_ctx.get("markPx") or 0.0)
                        if b_name and math.isfinite(m_px) and m_px > 0:
                            spot_px_by_coin[b_name] = m_px
        except Exception:
            pass
    non_usdc_spot_usd = 0.0
    for bal in spot_balances:
        if not isinstance(bal, dict):
            continue
        c_bal = str(bal.get("coin") or "").strip()
        if c_bal in {"", "USDC"}:
            continue
        tot_b = float(bal.get("total", 0.0) or 0.0)
        px_b = spot_px_by_coin.get(c_bal, 1.0 if c_bal.upper() in usd_spot_stables else 0.0)
        if tot_b > 0 and px_b > 0:
            non_usdc_spot_usd += tot_b * px_b

    usdc_found = False
    spot_usdc_total = 0.0
    spot_usdc_hold = 0.0
    for bal in spot_balances:
        if str(bal.get("coin")) == "USDC":
            usdc_found = True
            spot_total = float(bal.get("total", 0.0))
            spot_hold = float(bal.get("hold", 0.0))
            spot_usdc_total = max(0.0, spot_total) if math.isfinite(spot_total) else 0.0
            spot_usdc_hold = max(0.0, spot_hold) if math.isfinite(spot_hold) else 0.0
            if spot_total > 0 or is_unified_acct or non_usdc_spot_usd > 0:
                if abstraction:
                    is_unified = abstraction in {"unifiedAccount", "portfolioMargin"}
                else:
                    # Standard Accounts at 100% Perp margin have perps_eq > 0, withdrawable == 0, and spot_hold == 0;
                    # Unified Accounts mirror locked perp equity inside spot.USDC.hold (spot_hold >= 0.9 * perps_eq).
                    is_unified = withdrawable <= 0.0 and (
                        (perps_eq <= 0.0 and (spot_hold > 0.0 or bool(positions_sz)))
                        or (spot_hold > 0.0 and perps_eq > 0.0 and spot_hold >= 0.9 * perps_eq)
                    )
                is_unified_acct = is_unified
                if is_unified:
                    equity = max(0.0, spot_total) + non_usdc_spot_usd
                    perps_equity = equity
                    free_margin = max(0.0, spot_total - spot_hold)
                else:
                    # Standard Account: separate Perps and Spot wallets; Spot USDC cannot
                    # margin Perps without an explicit usdClassTransfer.
                    equity = perps_eq + max(0.0, spot_total) + non_usdc_spot_usd
                    perps_equity = perps_eq
                    free_margin = max(0.0, perps_eq - used_margin)
            break
    if not usdc_found and non_usdc_spot_usd > 0:
        if is_unified_acct:
            equity = non_usdc_spot_usd
            perps_equity = non_usdc_spot_usd
            free_margin = max(0.0, non_usdc_spot_usd - used_margin)
        else:
            equity = perps_eq + non_usdc_spot_usd
            perps_equity = perps_eq
            free_margin = max(0.0, perps_eq - used_margin)

    open_orders: list[dict[str, Any]] = []
    got_open_orders = False
    try:
        foo_resp = _post_testnet_info(client, {"type": "frontendOpenOrders", "user": account_address})
        foo_val = foo_resp.json()
        if isinstance(foo_val, list):
            open_orders = [o for o in foo_val if isinstance(o, dict)]
            got_open_orders = True
    except Exception:
        open_orders = []
    if not got_open_orders:
        oo_resp = _post_testnet_info(client, {"type": "openOrders", "user": account_address})
        oo_val = oo_resp.json()
        if isinstance(oo_val, list):
            open_orders = [o for o in oo_val if isinstance(o, dict)]
    return AccountSnapshot(
        equity_usd=equity,
        free_margin_usd=free_margin,
        positions_sz=positions_sz,
        open_orders=open_orders,
        observed_at_ms=int(time.time() * 1000),
        position_leverage=position_leverage,
        position_notional_usd=position_notional_usd,
        position_entry_px=position_entry_px,
        position_unrealized_pnl_usd=position_unrealized_pnl_usd,
        perps_equity_usd=perps_equity,
        is_unified=is_unified_acct,
        spot_usdc_usd=spot_usdc_total,
        spot_usdc_hold_usd=spot_usdc_hold,
    )


# --------------------------------------------------------------------------- Kill-switch & Order planner


def filter_unquoted_targets(
    target_weights: dict[str, float],
    bbo: dict[str, tuple[float, float, int]],
    *,
    max_missing_fraction: float = 0.35,
    book_tops: dict[str, BookTop] | None = None,
    blocked_coins: Iterable[str] | None = None,
) -> tuple[dict[str, float], list[str]]:
    """Drop thinly-quoted Testnet coins lacking a two-sided BBO unless missing share exceeds safety threshold.

    Fail-closed guarantee: if all targets are missing, if fewer than 2 quoted coins remain
    when >= 2 non-zero targets were requested, or if the share of coins whose book could NOT be
    read exceeds ``max_missing_fraction``, returns the original ``target_weights`` unchanged so
    ``check_kill_switch`` halts the cycle on systemic feed outages.

    When ``book_tops`` is given, a coin whose ``l2Book`` was read successfully but is empty or
    one-sided (``observed_ms > 0``) is an illiquid market, not a feed outage: it is always skipped
    and does not count toward the outage fraction.

    Coins in ``blocked_coins`` are excluded from ``target_weights`` up front without counting
    toward missing-quote outage fractions.
    """
    blocked_set = {str(c).strip().upper() for c in (blocked_coins or ()) if str(c).strip()}
    base_targets = (
        {c: w for c, w in target_weights.items() if str(c).strip().upper() not in blocked_set}
        if blocked_set
        else dict(target_weights)
    )
    nonzero = {c: float(w) for c, w in base_targets.items() if abs(float(w)) > 1e-9}
    if not nonzero:
        return dict(base_targets), []
    missing = sorted(c for c in nonzero if c not in bbo)
    if not missing:
        return dict(base_targets), []
    quoted_count = len(nonzero) - len(missing)
    if book_tops is None:
        missing_frac = len(missing) / len(nonzero)
        if quoted_count <= 0 or (len(nonzero) >= 2 and quoted_count < 2) or missing_frac > max_missing_fraction + 1e-9:
            return dict(base_targets), []
    else:
        outage = [c for c in missing if c not in book_tops or int(book_tops[c][2] or 0) <= 0]
        missing_frac = len(outage) / len(nonzero)
        if missing_frac > max_missing_fraction + 1e-9 or (quoted_count <= 0 and len(outage) > 0):
            return dict(base_targets), []
        if quoted_count <= 0 or (len(nonzero) >= 2 and quoted_count < 2):
            # Books were read cleanly (`observed_ms > 0`) yet <2 coins have two-sided Testnet BBO:
            # skip opening a 1-legged directional book without tripping a feed-outage kill-switch.
            return {}, sorted(nonzero.keys())
    missing_set = set(missing)
    filtered = {c: float(w) for c, w in base_targets.items() if c not in missing_set}
    return filtered, missing


def _coin_liquidity_rank(
    coin: str,
    asset_ctxs: dict[str, Any] | None,
) -> tuple[float, float]:
    """Return ``(day_vol_usd, oi_usd)`` for ``coin`` from ``asset_ctxs`` (0.0 fallback)."""
    ctx = (asset_ctxs or {}).get(coin)
    if ctx is None:
        return 0.0, 0.0
    raw_vol = ctx.get("day_ntl_vlm_usd") if isinstance(ctx, dict) else getattr(ctx, "day_ntl_vlm_usd", None)
    raw_oi = ctx.get("open_interest_usd") if isinstance(ctx, dict) else getattr(ctx, "open_interest_usd", None)
    try:
        vol = float(raw_vol) if raw_vol is not None else 0.0
    except (TypeError, ValueError):
        vol = 0.0
    try:
        oi = float(raw_oi) if raw_oi is not None else 0.0
    except (TypeError, ValueError):
        oi = 0.0
    return (vol if math.isfinite(vol) and vol > 0.0 else 0.0), (oi if math.isfinite(oi) and oi > 0.0 else 0.0)


def enforce_paper_live_universe_parity(
    target_weights: dict[str, float],
    paper_universe: Iterable[str] | None,
    *,
    pair_groups: Sequence[dict[str, float]] | None = None,
    foreign_coins: set[str] | None = None,
) -> tuple[dict[str, float], list[str]]:
    """Zero out target weights for coins absent from ``paper_universe`` (and their pair legs)."""
    if paper_universe is None:
        return dict(target_weights), []
    paper_set = {str(c).strip() for c in paper_universe if str(c).strip()}
    paper_upper = {c.upper() for c in paper_set}
    foreign = set(foreign_coins or ())
    out = dict(target_weights)
    mismatch: list[str] = []
    for coin, w in list(out.items()):
        if coin in foreign:
            continue
        if abs(float(w or 0.0)) <= 1e-9:
            continue
        if coin not in paper_set and str(coin).strip().upper() not in paper_upper:
            mismatch.append(coin)
            out[coin] = 0.0
    if pair_groups and mismatch:
        mismatch_set = set(mismatch)
        for pw in pair_groups:
            if not isinstance(pw, dict):
                continue
            if any(c in mismatch_set for c in pw):
                for c, pw_w in pw.items():
                    if c in foreign:
                        continue
                    if c in mismatch_set:
                        if c in out:
                            out[c] = 0.0
                    elif c in out:
                        nxt = round(float(out.get(c, 0.0)) - float(pw_w or 0.0), 8)
                        out[c] = 0.0 if abs(nxt) <= 1e-9 else nxt
    return out, sorted(set(mismatch))


# --------------------------------------------------------------------------- Wave 7 P0: Pair Execution Controller & Shortfall Attribution

PAIR_STATUS_PENDING = "pending"
PAIR_STATUS_PARTIAL_UNHEDGED = "partial_unhedged"
PAIR_STATUS_HEDGED = "hedged"
PAIR_STATUS_TTL_EXPIRED_UNWIND = "ttl_expired_unwind"
PAIR_STATUS_CLOSED = "closed"
VALID_PAIR_STATUSES = frozenset(
    {
        PAIR_STATUS_PENDING,
        PAIR_STATUS_PARTIAL_UNHEDGED,
        PAIR_STATUS_HEDGED,
        PAIR_STATUS_TTL_EXPIRED_UNWIND,
        PAIR_STATUS_CLOSED,
    }
)

PAIR_ACTION_HOLD = "hold"
PAIR_ACTION_CHASE_SECOND_LEG = "chase_second_leg"
PAIR_ACTION_TTL_UNWIND_FIRST_LEG = "ttl_unwind_first_leg"

DEFAULT_PAIR_UNHEDGED_TTL_S = 30.0
DEFAULT_PAIR_MAX_RESIDUAL_USD = 25.0


def canonical_pair_id(pair_spec: dict[str, float] | Sequence[str]) -> str:
    """Assign a canonical, deterministic ``pair_id`` (``LONG/SHORT`` or sorted legs) to a pair group."""
    if isinstance(pair_spec, dict):
        cleaned: list[tuple[str, float]] = []
        for raw_c, raw_w in pair_spec.items():
            coin = str(raw_c or "").strip()
            if not coin:
                continue
            try:
                w = float(raw_w)
            except (TypeError, ValueError):
                continue
            if math.isfinite(w) and abs(w) > 1e-12:
                cleaned.append((coin, w))
        longs = sorted(c for c, w in cleaned if w > 0.0)
        shorts = sorted(c for c, w in cleaned if w < 0.0)
        if longs and shorts:
            return f"{'+'.join(longs)}/{'+'.join(shorts)}"
        return "/".join(sorted(c for c, _ in cleaned))
    coins = sorted({str(c or "").strip() for c in pair_spec if str(c or "").strip()})
    return "/".join(coins)


def _extract_mid_from_bbo_or_px(raw: Any) -> float | None:
    """Extract a positive finite mid price from either a float or a ``(bid, ask, ...)`` quote tuple."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (tuple, list)) and len(raw) >= 2:
        try:
            bid = float(raw[0])
            ask = float(raw[1])
        except (TypeError, ValueError):
            return None
        if math.isfinite(bid) and math.isfinite(ask) and bid > 0.0 and ask >= bid:
            return 0.5 * (bid + ask)
        return None
    try:
        px = float(raw)
    except (TypeError, ValueError):
        return None
    return px if (math.isfinite(px) and px > 0.0) else None


def _normalize_trade_side_sign(raw_side: Any) -> float:
    s = str(raw_side or "").strip().lower()
    if s in {"buy", "b", "long", "+1", "1"}:
        return 1.0
    if s in {"sell", "s", "a", "short", "-1"}:
        return -1.0
    return 0.0


@dataclass
class PairExecutionState:
    """Lifecycle and unhedged-exposure state for a single 2-leg execution pair."""

    pair_id: str
    legs: tuple[str, ...]
    target_notional_usd: float
    filled_notional_by_leg: dict[str, float] = field(default_factory=dict)
    opened_ms: int = 0
    unhedged_since_ms: int | None = None
    unhedged_ttl_s: float = DEFAULT_PAIR_UNHEDGED_TTL_S
    max_residual_usd: float = DEFAULT_PAIR_MAX_RESIDUAL_USD
    status: str = PAIR_STATUS_PENDING
    target_notional_by_leg: dict[str, float] = field(default_factory=dict)
    residual_usd: float = 0.0
    unhedged_exposure_usd: float = 0.0
    unhedged_age_s: float = 0.0
    retired: bool = False

    def __post_init__(self) -> None:
        raw_legs: Any = self.legs
        derived_targets: dict[str, float] = {}
        if isinstance(raw_legs, dict):
            longs = sorted(
                str(c).strip()
                for c, w in raw_legs.items()
                if str(c).strip() and math.isfinite(float(w or 0.0)) and float(w or 0.0) > 0.0
            )
            shorts = sorted(
                str(c).strip()
                for c, w in raw_legs.items()
                if str(c).strip() and math.isfinite(float(w or 0.0)) and float(w or 0.0) < 0.0
            )
            others = sorted(
                str(c).strip()
                for c, w in raw_legs.items()
                if str(c).strip() and str(c).strip() not in set(longs) | set(shorts)
            )
            self.legs = tuple(longs + shorts + others)
            if not self.target_notional_by_leg:
                for c_raw, w_raw in raw_legs.items():
                    c_str = str(c_raw).strip()
                    if not c_str:
                        continue
                    try:
                        wv = float(w_raw)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(wv) and abs(wv) > 1e-12:
                        derived_targets[c_str] = math.copysign(abs(float(self.target_notional_usd or 0.0)), wv)
        else:
            self.legs = tuple(str(c).strip() for c in raw_legs if str(c).strip())

        if self.status not in VALID_PAIR_STATUSES:
            raise ValueError(f"Invalid PairExecutionState status {self.status!r}; expected one of {sorted(VALID_PAIR_STATUSES)}")
        self.target_notional_usd = max(0.0, float(self.target_notional_usd or 0.0)) if math.isfinite(float(self.target_notional_usd or 0.0)) else 0.0
        self.unhedged_ttl_s = max(0.0, float(self.unhedged_ttl_s)) if math.isfinite(float(self.unhedged_ttl_s)) else DEFAULT_PAIR_UNHEDGED_TTL_S
        self.max_residual_usd = max(0.0, float(self.max_residual_usd)) if math.isfinite(float(self.max_residual_usd)) else DEFAULT_PAIR_MAX_RESIDUAL_USD
        self.opened_ms = int(self.opened_ms or 0)
        self.unhedged_since_ms = int(self.unhedged_since_ms) if self.unhedged_since_ms is not None else None

        clean_filled: dict[str, float] = {}
        for c in self.legs:
            raw_v = self.filled_notional_by_leg.get(c, 0.0)
            try:
                fv = float(raw_v)
            except (TypeError, ValueError):
                fv = 0.0
            clean_filled[c] = fv if math.isfinite(fv) else 0.0
        self.filled_notional_by_leg = clean_filled

        if not self.target_notional_by_leg:
            if derived_targets:
                self.target_notional_by_leg = derived_targets
            elif len(self.legs) == 2 and self.target_notional_usd > 0.0:
                self.target_notional_by_leg = {
                    self.legs[0]: self.target_notional_usd,
                    self.legs[1]: -self.target_notional_usd,
                }
        else:
            self.target_notional_by_leg = {
                str(c).strip(): float(v)
                for c, v in self.target_notional_by_leg.items()
                if str(c).strip() and math.isfinite(float(v or 0.0))
            }

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "legs": list(self.legs),
            "target_notional_usd": round(self.target_notional_usd, 4),
            "target_notional_by_leg": {c: round(v, 4) for c, v in self.target_notional_by_leg.items()},
            "filled_notional_by_leg": {c: round(v, 4) for c, v in self.filled_notional_by_leg.items()},
            "opened_ms": self.opened_ms,
            "unhedged_since_ms": self.unhedged_since_ms,
            "unhedged_ttl_s": round(self.unhedged_ttl_s, 3),
            "max_residual_usd": round(self.max_residual_usd, 4),
            "status": self.status,
            "residual_usd": round(self.residual_usd, 4),
            "unhedged_exposure_usd": round(self.unhedged_exposure_usd, 4),
            "unhedged_age_s": round(self.unhedged_age_s, 3),
            "retired": bool(self.retired),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PairExecutionState":
        return cls(
            pair_id=str(data["pair_id"]),
            legs=tuple(str(c) for c in (data.get("legs") or ())),
            target_notional_usd=float(data.get("target_notional_usd", 0.0) or 0.0),
            filled_notional_by_leg={
                str(k): float(v) for k, v in (data.get("filled_notional_by_leg") or {}).items()
            },
            opened_ms=int(data.get("opened_ms", 0) or 0),
            unhedged_since_ms=(
                int(data["unhedged_since_ms"]) if data.get("unhedged_since_ms") is not None else None
            ),
            unhedged_ttl_s=float(data.get("unhedged_ttl_s", DEFAULT_PAIR_UNHEDGED_TTL_S)),
            max_residual_usd=float(data.get("max_residual_usd", DEFAULT_PAIR_MAX_RESIDUAL_USD)),
            status=str(data.get("status") or PAIR_STATUS_PENDING),
            target_notional_by_leg={
                str(k): float(v) for k, v in (data.get("target_notional_by_leg") or {}).items()
            },
            residual_usd=float(data.get("residual_usd", 0.0) or 0.0),
            unhedged_exposure_usd=float(data.get("unhedged_exposure_usd", 0.0) or 0.0),
            unhedged_age_s=float(data.get("unhedged_age_s", 0.0) or 0.0),
            retired=bool(data.get("retired", False)),
        )


@dataclass
class PairExecutionController:
    """Unified pair-level execution state machine with unhedged TTL & residual-risk control."""

    pairs: dict[str, PairExecutionState] = field(default_factory=dict)
    default_unhedged_ttl_s: float = DEFAULT_PAIR_UNHEDGED_TTL_S
    default_max_residual_usd: float = DEFAULT_PAIR_MAX_RESIDUAL_USD
    max_chase_spread_bps: float | None = None

    @classmethod
    def from_pair_groups(
        cls,
        pair_groups: Sequence[dict[str, float]],
        *,
        equity_usd: float = 0.0,
        opened_ms: int = 0,
        unhedged_ttl_s: float = DEFAULT_PAIR_UNHEDGED_TTL_S,
        max_residual_usd: float = DEFAULT_PAIR_MAX_RESIDUAL_USD,
        max_chase_spread_bps: float | None = None,
        foreign_coins: Iterable[str] | None = None,
    ) -> "PairExecutionController":
        ctrl = cls(
            default_unhedged_ttl_s=unhedged_ttl_s,
            default_max_residual_usd=max_residual_usd,
            max_chase_spread_bps=max_chase_spread_bps,
        )
        ctrl.sync_pair_groups(
            pair_groups,
            equity_usd=equity_usd,
            opened_ms=opened_ms,
            foreign_coins=foreign_coins,
        )
        return ctrl

    def register_pair(
        self,
        pair_weights_or_legs: dict[str, float] | Sequence[str],
        *,
        equity_usd: float = 0.0,
        target_notional_usd: float | None = None,
        opened_ms: int = 0,
        unhedged_ttl_s: float | None = None,
        max_residual_usd: float | None = None,
        pair_id: str | None = None,
    ) -> PairExecutionState:
        pid = str(pair_id).strip() if pair_id else canonical_pair_id(pair_weights_or_legs)
        if not pid:
            raise ValueError("Cannot register pair with empty pair_id / legs")
        eff_ttl = self.default_unhedged_ttl_s if unhedged_ttl_s is None else float(unhedged_ttl_s)
        eff_res = self.default_max_residual_usd if max_residual_usd is None else float(max_residual_usd)
        eq = max(0.0, float(equity_usd)) if math.isfinite(float(equity_usd)) else 0.0

        target_by_leg: dict[str, float] = {}
        if isinstance(pair_weights_or_legs, dict):
            longs = sorted(
                str(c).strip()
                for c, w in pair_weights_or_legs.items()
                if str(c).strip() and math.isfinite(float(w or 0.0)) and float(w or 0.0) > 1e-12
            )
            shorts = sorted(
                str(c).strip()
                for c, w in pair_weights_or_legs.items()
                if str(c).strip() and math.isfinite(float(w or 0.0)) and float(w or 0.0) < -1e-12
            )
            legs = tuple(longs + shorts)
            if not legs:
                legs = tuple(sorted(str(c).strip() for c in pair_weights_or_legs if str(c).strip()))
            for c in legs:
                w_val = float(pair_weights_or_legs.get(c, 0.0) or 0.0)
                if eq > 0.0:
                    target_by_leg[c] = w_val * eq
                elif target_notional_usd is not None and target_notional_usd > 0.0:
                    target_by_leg[c] = math.copysign(float(target_notional_usd), w_val)
            eff_target_ntl = (
                float(target_notional_usd)
                if (target_notional_usd is not None and math.isfinite(float(target_notional_usd)) and target_notional_usd > 0.0)
                else (
                    sum(abs(v) for v in target_by_leg.values()) / max(len(target_by_leg), 1)
                    if target_by_leg
                    else 0.0
                )
            )
        else:
            legs = tuple(str(c).strip() for c in pair_weights_or_legs if str(c).strip())
            eff_target_ntl = max(0.0, float(target_notional_usd or 0.0))
            if len(legs) == 2 and eff_target_ntl > 0.0:
                target_by_leg = {legs[0]: eff_target_ntl, legs[1]: -eff_target_ntl}

        existing = self.pairs.get(pid)
        if existing is not None:
            existing.target_notional_usd = eff_target_ntl
            if target_by_leg:
                existing.target_notional_by_leg = target_by_leg
            existing.unhedged_ttl_s = eff_ttl
            existing.max_residual_usd = eff_res
            existing.retired = False
            return existing

        st = PairExecutionState(
            pair_id=pid,
            legs=legs,
            target_notional_usd=eff_target_ntl,
            filled_notional_by_leg={c: 0.0 for c in legs},
            opened_ms=int(opened_ms or 0),
            unhedged_since_ms=None,
            unhedged_ttl_s=eff_ttl,
            max_residual_usd=eff_res,
            status=PAIR_STATUS_PENDING,
            target_notional_by_leg=target_by_leg,
        )
        self.pairs[pid] = st
        return st

    def sync_pair_groups(
        self,
        pair_groups: Sequence[dict[str, float]],
        *,
        equity_usd: float = 0.0,
        opened_ms: int = 0,
        foreign_coins: Iterable[str] | None = None,
    ) -> list[str]:
        foreign = {str(c).strip() for c in (foreign_coins or ()) if str(c).strip()}
        aggregated: dict[str, dict[str, float]] = {}
        for pw in pair_groups:
            if not isinstance(pw, dict):
                continue
            clean_pw = {
                str(c).strip(): float(w)
                for c, w in pw.items()
                if str(c).strip()
                and str(c).strip() not in foreign
                and isinstance(w, (int, float))
                and math.isfinite(float(w))
                and abs(float(w)) > 1e-9
            }
            if len(clean_pw) < 2:
                continue
            pid = canonical_pair_id(clean_pw)
            if pid not in aggregated:
                aggregated[pid] = dict(clean_pw)
            else:
                for c, w in clean_pw.items():
                    aggregated[pid][c] = aggregated[pid].get(c, 0.0) + w
        incoming_pids = set(aggregated)
        for old_pid, old_st in list(self.pairs.items()):
            if old_pid not in incoming_pids:
                old_st.retired = True
                old_st.target_notional_usd = 0.0
                old_st.target_notional_by_leg = {c: 0.0 for c in old_st.legs}
        registered: list[str] = []
        for pid in sorted(aggregated):
            self.register_pair(
                aggregated[pid],
                equity_usd=equity_usd,
                opened_ms=opened_ms,
                pair_id=pid,
            )
            registered.append(pid)
        return registered

    def _allocate_positions_to_pairs(self, positions_usd: dict[str, float]) -> dict[str, dict[str, float]]:
        """Allocate live signed USD positions across active pairs first, then leftover to retired pairs."""
        clean_pos: dict[str, float] = {}
        for raw_c, raw_v in (positions_usd or {}).items():
            c = str(raw_c or "").strip()
            if not c:
                continue
            try:
                v = float(raw_v)
            except (TypeError, ValueError):
                continue
            clean_pos[c] = v if (math.isfinite(v) and abs(v) > 1e-6) else 0.0

        coin_memberships: dict[str, list[PairExecutionState]] = {}
        for pid in sorted(self.pairs):
            st = self.pairs[pid]
            for c in st.legs:
                coin_memberships.setdefault(c, []).append(st)

        def _distribute(sts: list[PairExecutionState], coin: str, amount: float) -> None:
            if not sts or abs(amount) <= 1e-6:
                return
            if len(sts) == 1:
                allocated[sts[0].pair_id][coin] = amount
                return
            aligned = [
                (st, abs(float(st.target_notional_by_leg.get(coin, 0.0) or 0.0)))
                for st in sts
                if float(st.target_notional_by_leg.get(coin, 0.0) or 0.0) * amount > 0.0
            ]
            if not aligned:
                aligned = [
                    (st, max(abs(float(st.target_notional_by_leg.get(coin, 0.0) or 0.0)), float(st.target_notional_usd or 1.0)))
                    for st in sts
                ]
            tot_w = sum(w for _, w in aligned)
            if tot_w > 1e-12:
                for st, w in aligned:
                    allocated[st.pair_id][coin] += amount * (w / tot_w)
            else:
                share = amount / len(sts)
                for st in sts:
                    allocated[st.pair_id][coin] += share

        allocated: dict[str, dict[str, float]] = {pid: {c: 0.0 for c in st.legs} for pid, st in self.pairs.items()}
        for c, st_list in coin_memberships.items():
            pos_val = clean_pos.get(c, 0.0)
            active_sts = [st for st in st_list if not st.retired]
            retired_sts = [st for st in st_list if st.retired]

            # Virtually credit opposing shared-leg fills across active pairs when the exchange nets them out.
            long_active: list[tuple[PairExecutionState, float]] = []
            short_active: list[tuple[PairExecutionState, float]] = []
            for st in active_sts:
                t_c = float(st.target_notional_by_leg.get(c, 0.0) or 0.0)
                if abs(t_c) <= 1e-6:
                    continue
                other_progs: list[float] = []
                for other_c, other_t_raw in st.target_notional_by_leg.items():
                    if other_c == c:
                        continue
                    other_t = float(other_t_raw or 0.0)
                    if abs(other_t) <= 1e-6:
                        continue
                    live_other = clean_pos.get(other_c, 0.0)
                    other_progs.append(max(0.0, min(1.0, live_other / other_t)) if live_other * other_t > 0.0 else 0.0)
                pair_prog = min(other_progs) if other_progs else 0.0
                ready_usd = pair_prog * abs(t_c)
                if t_c > 0.0:
                    long_active.append((st, ready_usd))
                else:
                    short_active.append((st, ready_usd))

            long_ready = sum(r for _, r in long_active)
            short_ready = sum(r for _, r in short_active)
            offset_mag = min(long_ready, short_ready)
            if offset_mag > 1e-6:
                for st, ready in long_active:
                    if ready > 1e-9:
                        allocated[st.pair_id][c] += offset_mag * (ready / long_ready)
                for st, ready in short_active:
                    if ready > 1e-9:
                        allocated[st.pair_id][c] -= offset_mag * (ready / short_ready)

            if abs(pos_val) <= 1e-6:
                continue
            if active_sts and not retired_sts:
                if offset_mag > 1e-6:
                    rem_aligned = [
                        (
                            st,
                            max(
                                0.0,
                                abs(float(st.target_notional_by_leg.get(c, 0.0) or 0.0))
                                - abs(allocated[st.pair_id][c]),
                            ),
                        )
                        for st in active_sts
                        if float(st.target_notional_by_leg.get(c, 0.0) or 0.0) * pos_val > 0.0
                    ]
                    rem_cap = sum(w for _, w in rem_aligned)
                    if rem_cap > 1e-6:
                        for st, w in rem_aligned:
                            if w > 1e-9:
                                allocated[st.pair_id][c] += pos_val * (w / rem_cap)
                    else:
                        _distribute(active_sts, c, pos_val)
                else:
                    _distribute(active_sts, c, pos_val)
            elif active_sts and retired_sts:
                # Active pairs claim shared-leg exposure first up to their remaining aligned target notionals;
                # only genuine excess beyond active targets remains attributable to retired pairs.
                aligned_active = [
                    (
                        st,
                        max(
                            0.0,
                            abs(float(st.target_notional_by_leg.get(c, 0.0) or 0.0))
                            - (abs(allocated[st.pair_id][c]) if float(st.target_notional_by_leg.get(c, 0.0) or 0.0) * allocated[st.pair_id][c] > 0.0 else 0.0),
                        ),
                    )
                    for st in active_sts
                    if float(st.target_notional_by_leg.get(c, 0.0) or 0.0) * pos_val > 0.0
                ]
                aligned_target_sum = sum(w for _, w in aligned_active)
                if aligned_target_sum > 1e-6:
                    active_claim_mag = min(abs(pos_val), aligned_target_sum)
                    active_claim = math.copysign(active_claim_mag, pos_val)
                    for st, w in aligned_active:
                        if w > 1e-9:
                            allocated[st.pair_id][c] += active_claim * (w / aligned_target_sum)
                    rem_val = pos_val - active_claim
                    if abs(rem_val) > 1e-6:
                        _distribute(retired_sts, c, rem_val)
                else:
                    # Live position sign does not match any active target -> attribute to retired pairs.
                    _distribute(retired_sts, c, pos_val)
            else:
                _distribute(retired_sts, c, pos_val)
        return allocated

    @staticmethod
    def _pair_residual_usd(state: PairExecutionState) -> float:
        filled = state.filled_notional_by_leg
        raw_net = sum(float(filled.get(c, 0.0) or 0.0) for c in state.legs)
        if not state.target_notional_by_leg or len(state.legs) < 2:
            return raw_net
        target_net = sum(float(state.target_notional_by_leg.get(c, 0.0) or 0.0) for c in state.legs)
        if abs(target_net) <= 1e-6:
            return raw_net
        progress_vals: list[float] = []
        for c in state.legs:
            t_c = float(state.target_notional_by_leg.get(c, 0.0) or 0.0)
            f_c = float(filled.get(c, 0.0) or 0.0)
            if abs(t_c) <= 1e-9:
                continue
            prog = (f_c / t_c) if (f_c * t_c > 0.0) else 0.0
            progress_vals.append(max(0.0, min(1.0, prog)))
        matched_prog = min(progress_vals) if progress_vals else 0.0
        return raw_net - target_net * matched_prog

    def evaluate_pair_states(
        self,
        now_ms: int,
        positions_usd: dict[str, float],
        bbo: dict[str, tuple[float, float, int]] | None = None,
    ) -> list[dict[str, Any]]:
        """Evaluate every tracked pair and return explicit execution actions.

        Actions returned per pair:
        * ``"hold"``: flat/pending/closed, fully hedged within ``max_residual_usd``, or minor
          single-leg fill still within both ``max_residual_usd`` and ``unhedged_ttl_s``.
        * ``"chase_second_leg"``: ``abs(residual_usd) > max_residual_usd`` while still under
          ``unhedged_ttl_s`` and the lagging leg has executable liquidity.
        * ``"ttl_unwind_first_leg"``: ``unhedged_age_s >= unhedged_ttl_s`` while unhedged, OR
          residual breached while the lagging second leg is unquoted / exceeds ``max_chase_spread_bps``.
        """
        eval_ms = int(now_ms)
        quotes = bbo or {}
        allocated = self._allocate_positions_to_pairs(positions_usd)
        results: list[dict[str, Any]] = []

        pruned_retired: list[str] = []
        for pid in sorted(self.pairs):
            st = self.pairs[pid]
            leg_fills = allocated.get(pid, {c: 0.0 for c in st.legs})
            for c in st.legs:
                st.filled_notional_by_leg[c] = round(float(leg_fills.get(c, 0.0) or 0.0), 4)

            gross_filled = sum(abs(st.filled_notional_by_leg.get(c, 0.0)) for c in st.legs)
            if st.retired and gross_filled <= 1e-6:
                pruned_retired.append(pid)
                continue
            active_legs = [c for c in st.legs if abs(st.filled_notional_by_leg.get(c, 0.0)) > 1e-6]

            chase_coin: str | None = None
            chase_side: str | None = None
            chase_notional_usd = 0.0
            chase_spread_bps: float | None = None
            unwind_coin: str | None = None
            unwind_side: str | None = None
            unwind_notional_usd = 0.0

            if gross_filled <= 1e-6:
                if st.status != PAIR_STATUS_PENDING:
                    st.status = PAIR_STATUS_CLOSED
                st.unhedged_since_ms = None
                st.unhedged_age_s = 0.0
                st.residual_usd = 0.0
                st.unhedged_exposure_usd = 0.0
                action = PAIR_ACTION_HOLD
                reason = "pair_flat"
                unwind_legs_payload: list[dict[str, Any]] = []
            else:
                res_usd = self._pair_residual_usd(st)
                st.residual_usd = round(res_usd, 4)
                st.unhedged_exposure_usd = round(abs(res_usd), 4)
                both_legs_filled = len(active_legs) >= min(2, len(st.legs))
                within_residual = abs(res_usd) <= float(st.max_residual_usd) + 1e-9
                unwind_legs_payload = []

                if st.retired:
                    # Retired pair still holding exposure (even if balanced across legs) must
                    # generate closing unwind actions for all remaining gross legs rather than
                    # staying in the hedged/hold shortcut forever.
                    rem_legs = sorted(
                        (
                            (c, float(st.filled_notional_by_leg.get(c, 0.0)))
                            for c in st.legs
                            if abs(float(st.filled_notional_by_leg.get(c, 0.0))) > 1e-6
                        ),
                        key=lambda kv: (-abs(kv[1]), kv[0]),
                    )
                    unwind_legs_payload = [
                        {
                            "coin": c,
                            "side": "sell" if pos_v > 0.0 else "buy",
                            "notional_usd": round(abs(pos_v), 4),
                        }
                        for c, pos_v in rem_legs
                    ]
                    if rem_legs:
                        unwind_coin, unwind_pos = rem_legs[0]
                        unwind_side = "sell" if unwind_pos > 0.0 else "buy"
                        unwind_notional_usd = round(abs(unwind_pos), 4)
                    if st.unhedged_since_ms is None:
                        st.unhedged_since_ms = eval_ms
                    st.unhedged_age_s = round(max(0.0, (eval_ms - int(st.unhedged_since_ms)) / 1000.0), 3)
                    st.status = PAIR_STATUS_TTL_EXPIRED_UNWIND
                    action = PAIR_ACTION_TTL_UNWIND_FIRST_LEG
                    reason = "retired_pair_unwind"
                elif both_legs_filled and within_residual:
                    st.status = PAIR_STATUS_HEDGED
                    st.unhedged_since_ms = None
                    st.unhedged_age_s = 0.0
                    action = PAIR_ACTION_HOLD
                    reason = "hedged_within_residual"
                else:
                    if st.unhedged_since_ms is None:
                        st.unhedged_since_ms = eval_ms
                    age_s = max(0.0, (eval_ms - int(st.unhedged_since_ms)) / 1000.0)
                    st.unhedged_age_s = round(age_s, 3)

                    # Identify excess leg (to unwind) and lagging leg (to chase)
                    excess_candidates = [
                        (c, st.filled_notional_by_leg.get(c, 0.0))
                        for c in st.legs
                        if st.filled_notional_by_leg.get(c, 0.0) * res_usd > 1e-9
                    ]
                    if excess_candidates:
                        excess_candidates.sort(key=lambda kv: (-abs(kv[1]), kv[0]))
                        unwind_coin, unwind_pos = excess_candidates[0]
                        unwind_side = "sell" if unwind_pos > 0.0 else "buy"
                        unwind_notional_usd = round(min(abs(unwind_pos), abs(res_usd)), 4)

                    lag_candidates: list[tuple[str, float]] = []
                    for c in st.legs:
                        if c == unwind_coin:
                            continue
                        t_c = float(st.target_notional_by_leg.get(c, 0.0) or 0.0)
                        f_c = float(st.filled_notional_by_leg.get(c, 0.0) or 0.0)
                        deficit = t_c - f_c if abs(t_c) > 1e-9 else (-res_usd)
                        if deficit * res_usd < -1e-9:
                            lag_candidates.append((c, deficit))
                    if not lag_candidates:
                        for c in st.legs:
                            if c != unwind_coin:
                                lag_candidates.append((c, -res_usd))
                    if lag_candidates:
                        lag_candidates.sort(key=lambda kv: (-abs(kv[1]), kv[0]))
                        chase_coin, deficit_v = lag_candidates[0]
                        chase_side = "buy" if deficit_v > 0.0 else "sell"
                        chase_notional_usd = round(min(abs(deficit_v), abs(res_usd)), 4)

                    chase_quoted = True
                    if chase_coin is not None and quotes:
                        q_chase = quotes.get(chase_coin)
                        mid_c = _extract_mid_from_bbo_or_px(q_chase)
                        if mid_c is not None and isinstance(q_chase, (tuple, list)) and len(q_chase) >= 2:
                            chase_spread_bps = round(((float(q_chase[1]) - float(q_chase[0])) / mid_c) * 10_000.0, 2)
                        elif unwind_coin is not None and unwind_coin in quotes:
                            chase_quoted = False

                    spread_too_wide = (
                        self.max_chase_spread_bps is not None
                        and chase_spread_bps is not None
                        and chase_spread_bps > float(self.max_chase_spread_bps)
                    )

                    if age_s >= float(st.unhedged_ttl_s):
                        st.status = PAIR_STATUS_TTL_EXPIRED_UNWIND
                        action = PAIR_ACTION_TTL_UNWIND_FIRST_LEG
                        reason = "unhedged_ttl_expired"
                    elif not within_residual:
                        if not chase_quoted or spread_too_wide:
                            st.status = PAIR_STATUS_TTL_EXPIRED_UNWIND
                            action = PAIR_ACTION_TTL_UNWIND_FIRST_LEG
                            reason = "second_leg_unquoted" if not chase_quoted else "second_leg_spread_exceeded"
                        else:
                            st.status = PAIR_STATUS_PARTIAL_UNHEDGED
                            action = PAIR_ACTION_CHASE_SECOND_LEG
                            reason = "residual_exceeds_limit"
                    else:
                        st.status = PAIR_STATUS_PARTIAL_UNHEDGED
                        action = PAIR_ACTION_HOLD
                        reason = "partial_within_ttl_and_residual"
                    if action == PAIR_ACTION_TTL_UNWIND_FIRST_LEG and unwind_coin is not None and unwind_side is not None:
                        unwind_legs_payload = [
                            {
                                "coin": unwind_coin,
                                "side": unwind_side,
                                "notional_usd": unwind_notional_usd,
                            }
                        ]

            results.append(
                {
                    **st.to_dict(),
                    "action": action,
                    "reason": reason,
                    "chase_coin": chase_coin,
                    "chase_side": chase_side,
                    "chase_notional_usd": chase_notional_usd,
                    "chase_spread_bps": chase_spread_bps,
                    "unwind_coin": unwind_coin,
                    "unwind_side": unwind_side,
                    "unwind_notional_usd": unwind_notional_usd,
                    "unwind_legs": unwind_legs_payload,
                }
            )
        for pid in pruned_retired:
            self.pairs.pop(pid, None)
        return results

    def summary(self, evaluations: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        rows = evaluations if evaluations is not None else [st.to_dict() for _, st in sorted(self.pairs.items())]
        status_counts: dict[str, int] = {s: 0 for s in sorted(VALID_PAIR_STATUSES)}
        action_counts: dict[str, int] = {
            PAIR_ACTION_HOLD: 0,
            PAIR_ACTION_CHASE_SECOND_LEG: 0,
            PAIR_ACTION_TTL_UNWIND_FIRST_LEG: 0,
        }
        total_unhedged = 0.0
        for r in rows:
            st_name = str(r.get("status") or PAIR_STATUS_PENDING)
            status_counts[st_name] = status_counts.get(st_name, 0) + 1
            act = r.get("action")
            if isinstance(act, str) and act:
                action_counts[act] = action_counts.get(act, 0) + 1
            total_unhedged += abs(float(r.get("unhedged_exposure_usd", 0.0) or 0.0))
        return {
            "pair_count": len(rows),
            "status_counts": status_counts,
            "action_counts": action_counts,
            "total_unhedged_exposure_usd": round(total_unhedged, 4),
            "pairs": rows,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "default_unhedged_ttl_s": self.default_unhedged_ttl_s,
            "default_max_residual_usd": self.default_max_residual_usd,
            "max_chase_spread_bps": self.max_chase_spread_bps,
            "pairs": {pid: st.to_dict() for pid, st in sorted(self.pairs.items())},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PairExecutionController":
        raw_pairs = data.get("pairs") if isinstance(data.get("pairs"), dict) else {}
        return cls(
            pairs={str(pid): PairExecutionState.from_dict(st) for pid, st in raw_pairs.items() if isinstance(st, dict)},
            default_unhedged_ttl_s=float(data.get("default_unhedged_ttl_s", DEFAULT_PAIR_UNHEDGED_TTL_S)),
            default_max_residual_usd=float(data.get("default_max_residual_usd", DEFAULT_PAIR_MAX_RESIDUAL_USD)),
            max_chase_spread_bps=(
                float(data["max_chase_spread_bps"]) if data.get("max_chase_spread_bps") is not None else None
            ),
        )

    @classmethod
    def load_state(
        cls,
        path: Path,
        *,
        default_unhedged_ttl_s: float = DEFAULT_PAIR_UNHEDGED_TTL_S,
        default_max_residual_usd: float = DEFAULT_PAIR_MAX_RESIDUAL_USD,
        max_chase_spread_bps: float | None = None,
    ) -> "PairExecutionController":
        """Load persisted controller state from ``path`` (fail-safe to an empty controller)."""
        if path.is_file():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    return cls.from_dict(raw)
            except Exception:
                pass
        return cls(
            default_unhedged_ttl_s=default_unhedged_ttl_s,
            default_max_residual_usd=default_max_residual_usd,
            max_chase_spread_bps=max_chase_spread_bps,
        )

    def save_state(self, path: Path) -> None:
        """Atomically persist controller state to ``path`` so unhedged TTL timers survive restarts."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, default=str), encoding="utf-8")
        tmp.replace(path)


def compute_execution_shortfall_breakdown(
    paper_target_weights: dict[str, float],
    live_positions_usd: dict[str, float] | None = None,
    pre_trade_bbo_mids: dict[str, float | tuple[float, float, int]] | None = None,
    exec_prices: dict[str, float] | None = None,
    post_trade_markouts_bps: dict[str, float | dict[str, float]] | None = None,
    *,
    live_fills: Sequence[dict[str, Any]] | None = None,
    equity_usd: float = 0.0,
    paper_fee_bps: float = 1.5,
    live_fee_bps: float | dict[str, float] | None = None,
    universe_mismatch_pnl_usd: dict[str, float] | None = None,
    current_mids: dict[str, float | tuple[float, float, int]] | None = None,
    unhedged_drift_by_pair_usd: dict[str, float] | None = None,
    unhedged_events: Sequence[dict[str, Any]] | None = None,
    partial_fill_drift_usd: float | None = None,
) -> dict[str, Any]:
    """Decompose live-vs-paper execution tracking diff (bps) into 5 additive components.

    Sign convention (``live_minus_paper_bps``): negative bps indicate execution drag / shortfall
    hurting live relative to paper; positive bps indicate execution improvement. ``total_shortfall_bps``
    is guaranteed to equal the exact sum of the 5 rounded component bps fields.
    """
    paper_active_upper = {
        str(c).strip().upper()
        for c, w in (paper_target_weights or {}).items()
        if str(c).strip() and isinstance(w, (int, float)) and math.isfinite(float(w)) and abs(float(w)) > 1e-9
    }
    pos_map: dict[str, float] = {}
    for raw_c, raw_v in (live_positions_usd or {}).items():
        c = str(raw_c or "").strip()
        if not c:
            continue
        try:
            v = float(raw_v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(v) and abs(v) > 1e-9:
            pos_map[c] = v

    mids_pre = {
        str(c).strip(): m
        for c, raw in (pre_trade_bbo_mids or {}).items()
        if str(c).strip() and (m := _extract_mid_from_bbo_or_px(raw)) is not None
    }
    mids_cur = {
        str(c).strip(): m
        for c, raw in (current_mids or {}).items()
        if str(c).strip() and (m := _extract_mid_from_bbo_or_px(raw)) is not None
    }
    exec_map: dict[str, float] = {}
    for raw_c, raw_px in (exec_prices or {}).items():
        c = str(raw_c or "").strip()
        if not c:
            continue
        px = _extract_mid_from_bbo_or_px(raw_px)
        if px is not None:
            exec_map[c] = px

    # Build normalized list of execution fills (either caller-supplied or synthesized from positions/prices).
    norm_fills: list[dict[str, Any]] = []
    if live_fills is not None:
        for fl in live_fills:
            if isinstance(fl, dict):
                norm_fills.append(dict(fl))
    else:
        for c, signed_usd in sorted(pos_map.items()):
            norm_fills.append(
                {
                    "coin": c,
                    "side": "buy" if signed_usd > 0.0 else "sell",
                    "notional_usd": abs(signed_usd),
                    "exec_px": exec_map.get(c),
                    "arrival_mid": mids_pre.get(c),
                }
            )

    def _resolve_live_fee_bps(coin: str, fl: dict[str, Any]) -> float:
        raw_fb = fl.get("fee_bps")
        if raw_fb is not None and not isinstance(raw_fb, bool):
            try:
                v = float(raw_fb)
                if math.isfinite(v):
                    return v
            except (TypeError, ValueError):
                pass
        if isinstance(live_fee_bps, dict):
            raw_c = live_fee_bps.get(coin)
            if raw_c is not None:
                try:
                    v = float(raw_c)
                    if math.isfinite(v):
                        return v
                except (TypeError, ValueError):
                    pass
        elif live_fee_bps is not None:
            try:
                v = float(live_fee_bps)
                if math.isfinite(v):
                    return v
            except (TypeError, ValueError):
                pass
        tif_s = str(fl.get("tif") or fl.get("liquidity") or "").strip().lower()
        if tif_s in {"ioc", "taker", "market"}:
            return 4.5
        return float(paper_fee_bps)

    def _resolve_markout_bps(coin: str, fl: dict[str, Any]) -> tuple[float | None, float | None, float | None]:
        mk5: float | None = None
        mk30: float | None = None
        eff: float | None = None
        for k_attr, target in (("markout_5s_bps", "5s"), ("markout_30s_bps", "30s"), ("markout_bps", "eff")):
            raw_m = fl.get(k_attr)
            if raw_m is not None and not isinstance(raw_m, bool):
                try:
                    mv = float(raw_m)
                    if math.isfinite(mv):
                        if target == "5s":
                            mk5 = mv
                        elif target == "30s":
                            mk30 = mv
                        else:
                            eff = mv
                except (TypeError, ValueError):
                    pass
        if eff is None and mk5 is None and mk30 is None and post_trade_markouts_bps and coin in post_trade_markouts_bps:
            raw_pm = post_trade_markouts_bps[coin]
            if isinstance(raw_pm, dict):
                for key5 in ("5s", "+5s", "markout_5s_bps"):
                    if key5 in raw_pm and raw_pm[key5] is not None:
                        try:
                            mv = float(raw_pm[key5])
                            if math.isfinite(mv):
                                mk5 = mv
                                break
                        except (TypeError, ValueError):
                            pass
                for key30 in ("30s", "+30s", "markout_30s_bps"):
                    if key30 in raw_pm and raw_pm[key30] is not None:
                        try:
                            mv = float(raw_pm[key30])
                            if math.isfinite(mv):
                                mk30 = mv
                                break
                        except (TypeError, ValueError):
                            pass
                if mk30 is not None:
                    eff = mk30
                elif mk5 is not None:
                    eff = mk5
            elif raw_pm is not None and not isinstance(raw_pm, bool):
                try:
                    mv = float(raw_pm)
                    if math.isfinite(mv):
                        eff = mv
                except (TypeError, ValueError):
                    pass
        if eff is None:
            eff = mk30 if mk30 is not None else mk5
        return eff, mk5, mk30

    # Determine denominator (equity_usd preferred; else gross notional fallback).
    gross_fill_ntl = 0.0
    for fl in norm_fills:
        c = str(fl.get("coin") or "").strip()
        ntl = _safe_finite_float(fl.get("notional_usd"), 0.0)
        if ntl <= 0.0:
            sz = abs(_safe_finite_float(fl.get("sz"), 0.0))
            px = _extract_mid_from_bbo_or_px(fl.get("exec_px") or fl.get("px")) or exec_map.get(c) or mids_pre.get(c) or 0.0
            ntl = sz * px
        gross_fill_ntl += abs(ntl)
    gross_pos_ntl = sum(abs(v) for v in pos_map.values())
    eq_clean = float(equity_usd) if (isinstance(equity_usd, (int, float)) and math.isfinite(float(equity_usd)) and float(equity_usd) > 0.0) else 0.0
    denom_usd = eq_clean if eq_clean > 0.0 else max(gross_fill_ntl, gross_pos_ntl, 1.0)

    # 1. Universe mismatch (live positions or fills on coins outside active paper_target_weights).
    mismatch_coins: set[str] = set()
    mismatch_notional_usd = 0.0
    mismatch_usd = 0.0
    explicit_mismatch_coins: set[str] = set()

    for c, signed_usd in pos_map.items():
        if c.upper() not in paper_active_upper:
            mismatch_coins.add(c)
            mismatch_notional_usd += abs(signed_usd)
            if universe_mismatch_pnl_usd is not None and c in universe_mismatch_pnl_usd:
                mismatch_usd += _safe_finite_float(universe_mismatch_pnl_usd[c], 0.0)
                explicit_mismatch_coins.add(c)
            elif c in mids_cur and c in mids_pre:
                mismatch_usd += signed_usd * ((mids_cur[c] - mids_pre[c]) / mids_pre[c])
                explicit_mismatch_coins.add(c)

    if universe_mismatch_pnl_usd:
        for raw_c, raw_pnl in universe_mismatch_pnl_usd.items():
            c = str(raw_c or "").strip()
            if c and c not in explicit_mismatch_coins and c.upper() not in paper_active_upper:
                mismatch_coins.add(c)
                mismatch_usd += _safe_finite_float(raw_pnl, 0.0)
                explicit_mismatch_coins.add(c)

    # 2, 4, 5. Per-fill spread slippage, adverse markout, and fee diff (plus off-universe fallback into mismatch).
    spread_slip_usd = 0.0
    markout_usd = 0.0
    fee_diff_usd = 0.0
    drift_usd = 0.0
    fills_analyzed = 0
    mk5_weighted_num = 0.0
    mk5_weighted_den = 0.0
    mk30_weighted_num = 0.0
    mk30_weighted_den = 0.0

    for fl in norm_fills:
        c = str(fl.get("coin") or "").strip()
        if not c:
            continue
        sgn = _normalize_trade_side_sign(fl.get("side"))
        if sgn == 0.0 and c in pos_map:
            sgn = 1.0 if pos_map[c] > 0.0 else -1.0
        px = _extract_mid_from_bbo_or_px(fl.get("exec_px") if fl.get("exec_px") is not None else fl.get("px"))
        if px is None:
            px = exec_map.get(c)
        mid = _extract_mid_from_bbo_or_px(fl.get("arrival_mid") if fl.get("arrival_mid") is not None else fl.get("pre_trade_mid"))
        if mid is None:
            mid = mids_pre.get(c)
        ntl = abs(_safe_finite_float(fl.get("notional_usd"), 0.0))
        if ntl <= 0.0:
            sz = abs(_safe_finite_float(fl.get("sz"), 0.0))
            ref_p = px or mid or 0.0
            ntl = sz * ref_p
        if ntl <= 0.0:
            continue
        fills_analyzed += 1

        is_off_universe = c.upper() not in paper_active_upper
        if is_off_universe:
            mismatch_coins.add(c)
            if c in explicit_mismatch_coins:
                continue
            if fl.get("pnl_usd") is not None:
                mismatch_usd += _safe_finite_float(fl.get("pnl_usd"), 0.0)
                continue
            # Attribute off-universe fill impact directly to universe_mismatch_usd so in-universe buckets stay pure.
            off_impact = 0.0
            if sgn != 0.0 and px is not None and mid is not None and mid > 0.0:
                off_impact += sgn * ((mid - px) / mid) * ntl
            mk_eff, _, _ = _resolve_markout_bps(c, fl)
            if mk_eff is not None:
                off_impact += ntl * (mk_eff / 10_000.0)
            if fl.get("fee_usd") is not None:
                off_impact -= _safe_finite_float(fl.get("fee_usd"), 0.0)
            else:
                off_impact -= ntl * (_resolve_live_fee_bps(c, fl) / 10_000.0)
            mismatch_usd += off_impact
            continue

        # In-universe spread slippage: live vs arrival mid (buy below mid = positive; buy above mid = negative).
        if sgn != 0.0 and px is not None and mid is not None and mid > 0.0:
            spread_slip_usd += sgn * ((mid - px) / mid) * ntl

        # In-universe adverse markout (+5s/+30s signed post-fill return).
        mk_eff, mk5, mk30 = _resolve_markout_bps(c, fl)
        if mk_eff is not None:
            markout_usd += ntl * (mk_eff / 10_000.0)
        if mk5 is not None:
            mk5_weighted_num += mk5 * ntl
            mk5_weighted_den += ntl
        if mk30 is not None:
            mk30_weighted_num += mk30 * ntl
            mk30_weighted_den += ntl

        # In-universe fee diff: paper assumed fee - actual live fee (higher live fee = negative drag).
        assumed_paper_bps = _safe_finite_float(fl.get("paper_fee_bps"), float(paper_fee_bps))
        paper_fee_u = ntl * (assumed_paper_bps / 10_000.0)
        if fl.get("fee_usd") is not None:
            actual_fee_u = _safe_finite_float(fl.get("fee_usd"), 0.0)
        else:
            actual_fee_u = ntl * (_resolve_live_fee_bps(c, fl) / 10_000.0)
        fee_diff_usd += paper_fee_u - actual_fee_u

        # Optional fill-level unhedged MTM drift between leg 1 fill and leg 2 hedge.
        if fl.get("unhedged_drift_usd") is not None:
            drift_usd += _safe_finite_float(fl.get("unhedged_drift_usd"), 0.0)
        elif fl.get("unhedged_drift_bps") is not None:
            drift_usd += ntl * (_safe_finite_float(fl.get("unhedged_drift_bps"), 0.0) / 10_000.0)
        elif fl.get("mid_at_hedge") is not None and sgn != 0.0:
            m_hedge = _extract_mid_from_bbo_or_px(fl.get("mid_at_hedge"))
            m_start = mid or px
            if m_hedge is not None and m_start is not None and m_start > 0.0:
                drift_usd += (sgn * ntl) * ((m_hedge - m_start) / m_start)

    # 3. Partial-fill unhedged MTM drift from explicit pair/event inputs.
    if partial_fill_drift_usd is not None:
        drift_usd += _safe_finite_float(partial_fill_drift_usd, 0.0)
    if unhedged_drift_by_pair_usd:
        for v_d in unhedged_drift_by_pair_usd.values():
            drift_usd += _safe_finite_float(v_d, 0.0)
    if unhedged_events:
        for ev in unhedged_events:
            if not isinstance(ev, dict):
                continue
            if ev.get("drift_usd") is not None:
                drift_usd += _safe_finite_float(ev.get("drift_usd"), 0.0)
                continue
            unh_ntl = _safe_finite_float(ev.get("unhedged_notional_usd"), 0.0)
            if ev.get("drift_bps") is not None and abs(unh_ntl) > 0.0:
                drift_usd += abs(unh_ntl) * (_safe_finite_float(ev.get("drift_bps"), 0.0) / 10_000.0)
                continue
            s_mid = _extract_mid_from_bbo_or_px(ev.get("start_mid"))
            e_mid = _extract_mid_from_bbo_or_px(ev.get("end_mid"))
            if s_mid is not None and e_mid is not None and s_mid > 0.0 and abs(unh_ntl) > 0.0:
                drift_usd += unh_ntl * ((e_mid - s_mid) / s_mid)

    scale = 10_000.0 / denom_usd
    u_bps = round(mismatch_usd * scale, 4)
    s_bps = round(spread_slip_usd * scale, 4)
    p_bps = round(drift_usd * scale, 4)
    a_bps = round(markout_usd * scale, 4)
    f_bps = round(fee_diff_usd * scale, 4)
    total_bps = round(u_bps + s_bps + p_bps + a_bps + f_bps, 4)

    return {
        "universe_mismatch_bps": u_bps,
        "spread_slippage_bps": s_bps,
        "partial_fill_drift_bps": p_bps,
        "adverse_markout_bps": a_bps,
        "fee_diff_bps": f_bps,
        "total_shortfall_bps": total_bps,
        "sign_convention": "live_minus_paper_bps",
        "denom_equity_usd": round(denom_usd, 4),
        "components_usd": {
            "universe_mismatch_usd": round(mismatch_usd, 6),
            "spread_slippage_usd": round(spread_slip_usd, 6),
            "partial_fill_drift_usd": round(drift_usd, 6),
            "adverse_markout_usd": round(markout_usd, 6),
            "fee_diff_usd": round(fee_diff_usd, 6),
            "total_shortfall_usd": round(mismatch_usd + spread_slip_usd + drift_usd + markout_usd + fee_diff_usd, 6),
        },
        "universe_mismatch_coins": sorted(mismatch_coins),
        "universe_mismatch_notional_usd": round(mismatch_notional_usd, 4),
        "fills_analyzed": fills_analyzed,
        "avg_markout_5s_bps": round(mk5_weighted_num / mk5_weighted_den, 4) if mk5_weighted_den > 0.0 else None,
        "avg_markout_30s_bps": round(mk30_weighted_num / mk30_weighted_den, 4) if mk30_weighted_den > 0.0 else None,
    }


def audit_paired_universe_parity(
    live_positions: dict[str, float],
    pair_groups: Sequence[dict[str, float]] | None,
    *,
    paper_universe: Iterable[str] | None = None,
    foreign_coins: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Verify every active live coin on Testnet belongs to an active paired paper leg with live partner."""
    foreign_upper = {str(c).strip().upper() for c in (foreign_coins or ()) if str(c).strip()}
    active_live: dict[str, float] = {}
    for raw_c, raw_v in (live_positions or {}).items():
        c = str(raw_c or "").strip()
        if not c or c.upper() in foreign_upper:
            continue
        try:
            v = float(raw_v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(v) and abs(v) > 1e-12:
            active_live[c] = v

    valid_pairs: list[dict[str, float]] = []
    paired_paper_upper: set[str] = set()
    active_pair_ids: list[str] = []
    for pw in pair_groups or ():
        if not isinstance(pw, dict):
            continue
        clean_pw = {
            str(c).strip(): float(w)
            for c, w in pw.items()
            if str(c).strip()
            and str(c).strip().upper() not in foreign_upper
            and isinstance(w, (int, float))
            and math.isfinite(float(w))
            and abs(float(w)) > 1e-9
        }
        has_pos = any(w > 0.0 for w in clean_pw.values())
        has_neg = any(w < 0.0 for w in clean_pw.values())
        if len(clean_pw) >= 2 and has_pos and has_neg:
            valid_pairs.append(clean_pw)
            paired_paper_upper.update(c.upper() for c in clean_pw)
            pid = canonical_pair_id(clean_pw)
            if pid and pid not in active_pair_ids:
                active_pair_ids.append(pid)

    all_paper_upper = set(paired_paper_upper)
    if paper_universe is not None:
        all_paper_upper.update(
            str(c).strip().upper()
            for c in paper_universe
            if str(c).strip() and str(c).strip().upper() not in foreign_upper
        )

    live_by_upper = {c.upper(): v for c, v in active_live.items()}
    covered_upper: set[str] = set()
    if valid_pairs and live_by_upper:
        ref_eq = max(sum(abs(v) for v in live_by_upper.values()), 1.0)
        valid_pairs_upper = [{c.upper(): float(w) for c, w in pw.items()} for pw in valid_pairs]
        parity_ctrl = PairExecutionController.from_pair_groups(valid_pairs_upper, equity_usd=ref_eq)
        allocated_by_pair = parity_ctrl._allocate_positions_to_pairs(live_by_upper)
        for alloc_map in allocated_by_pair.values():
            held_in_pair = [cu for cu, v in alloc_map.items() if abs(v) > 1e-6]
            if len(held_in_pair) < 2:
                continue
            has_live_long = any(alloc_map[cu] > 1e-6 for cu in held_in_pair)
            has_live_short = any(alloc_map[cu] < -1e-6 for cu in held_in_pair)
            if has_live_long and has_live_short:
                covered_upper.update(held_in_pair)

    orphan_coins: list[str] = []
    unpaired_coins: list[str] = []
    covered_coins: list[str] = []
    for c in sorted(active_live):
        cu = c.upper()
        if cu not in all_paper_upper:
            orphan_coins.append(c)
        elif cu in covered_upper:
            covered_coins.append(c)
        else:
            unpaired_coins.append(c)

    coverage_ratio = 1.0 if not active_live else round(len(covered_coins) / len(active_live), 4)
    return {
        "orphan_coins": orphan_coins,
        "unpaired_coins": unpaired_coins,
        "paired_coverage_ratio": coverage_ratio,
        "parity_ok": len(orphan_coins) == 0 and len(unpaired_coins) == 0,
        "active_live_coins": sorted(active_live.keys()),
        "covered_paired_coins": covered_coins,
        "active_pair_ids": sorted(active_pair_ids),
    }


def cap_targets_to_top_liquid_coins(
    target_weights: dict[str, float],
    *,
    max_active_coins: int,
    asset_ctxs: dict[str, Any] | None = None,
    pair_groups: Sequence[dict[str, float]] | None = None,
    equity_usd: float | None = None,
) -> tuple[dict[str, float], list[str]]:
    """Cap non-zero target weights to at most ``max_active_coins`` most-liquid coins.

    Ranks by ``(day_vol_usd, oi_usd, abs(weight))`` descending. When ``pair_groups``
    are provided, complete pairs are ranked together by minimum leg liquidity so pair
    neutrality is never broken by partial leg truncation.
    """
    _ = equity_usd  # reserved for caller context / future scaling hooks
    nonzero = {c: float(w) for c, w in target_weights.items() if abs(float(w or 0.0)) > 1e-9}
    if max_active_coins <= 0 or len(nonzero) <= max_active_coins:
        return dict(target_weights), []

    kept_coins: set[str] = set()
    active_pairs: list[dict[str, float]] = []
    dropped_pairs: list[dict[str, float]] = []

    if pair_groups:
        paired_coins: set[str] = set()
        units: list[tuple[tuple[float, float, float], tuple[str, ...], dict[str, float] | None]] = []
        for pw in pair_groups:
            if not isinstance(pw, dict):
                continue
            legs = [c for c, w in pw.items() if abs(float(w or 0.0)) > 1e-9]
            if not legs or not all(c in nonzero for c in legs):
                continue
            active_pairs.append(pw)
            paired_coins.update(legs)
            ranks = [_coin_liquidity_rank(c, asset_ctxs) for c in legs]
            score = (
                min(r[0] for r in ranks),
                min(r[1] for r in ranks),
                min(abs(float(pw[c])) for c in legs),
            )
            units.append((score, tuple(sorted(legs)), pw))
        for c in sorted(nonzero):
            if c not in paired_coins:
                vol, oi = _coin_liquidity_rank(c, asset_ctxs)
                units.append(((vol, oi, abs(nonzero[c])), (c,), None))
        units.sort(key=lambda item: (-item[0][0], -item[0][1], -item[0][2], item[1]))
        for _, unit_coins, pw in units:
            new_coins = set(unit_coins) - kept_coins
            if len(kept_coins) + len(new_coins) <= max_active_coins:
                kept_coins.update(unit_coins)
            elif pw is not None:
                dropped_pairs.append(pw)
    else:
        ranked = sorted(
            nonzero,
            key=lambda c: (*(-v for v in _coin_liquidity_rank(c, asset_ctxs)), -abs(nonzero[c]), c),
        )
        kept_coins = set(ranked[:max_active_coins])

    out: dict[str, float] = {
        c: float(w) for c, w in target_weights.items() if abs(float(w or 0.0)) <= 1e-9
    }
    for c in sorted(kept_coins):
        out[c] = nonzero[c]
    for pw in dropped_pairs:
        for c, w_p in pw.items():
            if c in out:
                adj = out[c] - float(w_p or 0.0)
                if abs(adj) <= 1e-6:
                    del out[c]
                else:
                    out[c] = adj

    dropped = sorted(c for c in nonzero if c not in out or abs(out[c]) <= 1e-9)
    return out, dropped


def drawdown_pct(equity_usd: float, high_water_mark_usd: float) -> float:
    """Percent drawdown of ``equity_usd`` below the high-water mark (0 when at/above HWM or HWM unset)."""
    if not (math.isfinite(equity_usd) and math.isfinite(high_water_mark_usd)) or high_water_mark_usd <= 0:
        return 0.0
    return max(0.0, (1.0 - equity_usd / high_water_mark_usd) * 100.0)


def capital_loss_pct(equity_usd: float, capital_base_usd: float | None) -> float | None:
    """Percent loss of ``equity_usd`` versus net external capital (``None`` when the base is unknown)."""
    if (
        capital_base_usd is None
        or not math.isfinite(capital_base_usd)
        or capital_base_usd <= 0
        or not math.isfinite(equity_usd)
    ):
        return None
    return max(0.0, (1.0 - equity_usd / capital_base_usd) * 100.0)


def check_kill_switch(
    account: AccountSnapshot,
    target_weights: dict[str, float],
    bbo: dict[str, tuple[float, float, int]],
    limits: RiskLimits,
    *,
    high_water_mark_usd: float,
    now_ms: int | None = None,
    retained_coins: set[str] | None = None,
    oracle_equity_usd: float | None = None,
    capital_base_usd: float | None = None,
) -> list[str]:
    """Return list of risk violations; non-empty list halts new entries and cancels open orders.

    ``retained_coins`` are held non-target coins the planner will *not* close (another engine's
    inventory), so their notional counts toward gross leverage even when quoted.
    ``capital_base_usd`` is the net external capital (deposits - withdrawals) behind the
    ``capital_floor`` gate; when unknown the floor is not evaluated.
    """
    retained = set(retained_coins or ())
    now = now_ms if now_ms is not None else int(time.time() * 1000)
    reasons: list[str] = []

    perp_eq = effective_perp_equity_usd(account)
    if not (math.isfinite(account.equity_usd) and math.isfinite(account.free_margin_usd) and math.isfinite(perp_eq)):
        reasons.append("non_finite_account_snapshot")
        return reasons
    if any(not math.isfinite(float(w)) for w in target_weights.values()):
        reasons.append("non_finite_target_weight")
        return reasons

    eff_dd_eq = account.equity_usd
    if oracle_equity_usd is not None and math.isfinite(oracle_equity_usd):
        eff_dd_eq = min(eff_dd_eq, float(oracle_equity_usd))

    if eff_dd_eq <= 0:
        reasons.append("zero_or_negative_equity")
        return reasons

    if high_water_mark_usd > 0:
        dd_pct = drawdown_pct(eff_dd_eq, high_water_mark_usd)
        if dd_pct >= limits.max_drawdown_pct:
            reasons.append(f"drawdown_limit:{dd_pct:.2f}%>={limits.max_drawdown_pct:.2f}%")

    if limits.max_capital_loss_pct > 0:
        cap_loss = capital_loss_pct(eff_dd_eq, capital_base_usd)
        if cap_loss is not None and cap_loss >= limits.max_capital_loss_pct:
            reasons.append(f"capital_floor:{cap_loss:.2f}%>={limits.max_capital_loss_pct:.2f}%")

    free_pct = (account.free_margin_usd / perp_eq) * 100.0 if perp_eq > 0 else 0.0
    if free_pct < limits.min_free_margin_pct:
        reasons.append(f"low_free_margin:{free_pct:.1f}%<{limits.min_free_margin_pct:.1f}%")

    gross = 0.0
    for c in set(target_weights.keys()) | set(account.positions_sz.keys()):
        tw = abs(float(target_weights.get(c, 0.0) or 0.0))
        sz = float(account.positions_sz.get(c, 0.0) or 0.0)
        if abs(sz) > 1e-12:
            ntl_abs = abs(float(account.position_notional_usd.get(c, 0.0) or 0.0))
            held_w = (ntl_abs / perp_eq) if perp_eq > 0 else (999.0 if ntl_abs > 0 else 0.0)
        else:
            held_w = 0.0
        if c not in bbo or c in retained:
            # Unquoted orphans and MM-retained coins cannot be rebalanced by the BBO planner;
            # count whichever is larger between held notional and any target weight without double-counting.
            gross += max(tw, held_w)
        else:
            gross += tw
    if gross > limits.max_gross_leverage + 1e-9:
        reasons.append(f"gross_leverage:{gross:.2f}x>{limits.max_gross_leverage:.2f}x")

    for coin, w in target_weights.items():
        cap_w = limits.coin_weight_cap(coin)
        if cap_w > 0 and abs(w) > cap_w + 1e-9:
            reasons.append(f"coin_cap:{coin}={abs(w):.2f}>{cap_w:.2f}")

    for coin, w in target_weights.items():
        if coin not in bbo:
            if abs(w) > 1e-9:
                reasons.append(f"missing_quote:{coin}")
            continue
        age_sec = (now - bbo[coin][2]) / 1000.0
        if age_sec > limits.max_stale_feed_sec:
            reasons.append(f"stale_feed:{coin}={age_sec:.1f}s>{limits.max_stale_feed_sec:.1f}s")

    return reasons


def fetch_testnet_funding_apr(client: httpx.Client) -> dict[str, float]:
    """Read current annualized funding APR (%) per coin from Hyperliquid Testnet ``metaAndAssetCtxs``."""
    try:
        resp = _post_testnet_info(client, {"type": "metaAndAssetCtxs"})
        payload = resp.json()
        if not (isinstance(payload, list) and len(payload) == 2):
            return {}
        meta, ctxs = payload
        out: dict[str, float] = {}
        for u, ctx in zip(meta.get("universe") or [], ctxs or [], strict=False):
            coin = str(u.get("name") or "").strip()
            if coin:
                out[coin] = float(ctx.get("funding", 0.0) or 0.0) * 24.0 * 365.0 * 100.0
        return out
    except Exception:
        return {}


def is_pre_settlement_neg_funding_trap(ts_ms: int, funding_apr_pct: float, limits: RiskLimits) -> bool:
    """Return True during T-5m..T0 UTC when opening a new long on extreme negative funding (``APR <= -25%``).

    17-day OOS study (17,874 settlements) showed ``naive_harvest_5m`` loses -5.85 bps net due to
    simultaneous harvester unwind immediately after ``:00``.
    """
    if not limits.avoid_pre_settlement_neg_funding or not math.isfinite(funding_apr_pct):
        return False
    sec_in_hour = (int(ts_ms) // 1000) % 3600
    cutoff_sec = max(0, (60 - int(limits.pre_settlement_window_min)) * 60)
    return sec_in_hour >= cutoff_sec and funding_apr_pct <= limits.neg_funding_apr_threshold


def is_funding_settlement_blackout(ts_ms: int, limits: RiskLimits) -> bool:
    """Return True during 59:30-00:30 UTC around hourly funding settlement for non-urgent ALO opens."""
    if not limits.block_settlement_alo_blackout or ts_ms <= 0:
        return False
    blackout = max(0, int(limits.settlement_blackout_sec))
    if blackout <= 0:
        return False
    sec_in_hour = (int(ts_ms) // 1000) % 3600
    return sec_in_hour >= (3600 - blackout) or sec_in_hour < blackout


def load_mm_calibration_kappa(data_root: Path | None) -> dict[str, dict[str, float]]:
    """Load empirical ``kappa_per_bp`` and ``empirical_sigma_1s_bps`` from ``hl_mm_calibration/calibration.json``."""
    if data_root is None:
        return {}
    cal_path = Path(data_root) / "hl_mm_calibration" / "calibration.json"
    if not cal_path.is_file():
        return {}
    try:
        raw = json.loads(cal_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, float]] = {}
    for coin, cal in raw.items():
        if not isinstance(cal, dict):
            continue
        try:
            kappa = float(cal.get("kappa_per_bp") or 0.0)
        except (TypeError, ValueError):
            kappa = 0.0
        try:
            sig = float(cal.get("empirical_sigma_1s_bps") or 0.0)
        except (TypeError, ValueError):
            sig = 0.0
        if math.isfinite(kappa) and kappa > 0.0:
            out[str(coin).strip().upper()] = {
                "kappa_per_bp": kappa,
                "empirical_sigma_1s_bps": sig if (math.isfinite(sig) and sig > 0.0) else 0.0,
            }
    return out


def compute_kappa_alo_passive_px(
    side: str,
    bid: float,
    ask: float,
    sz_decimals: int,
    *,
    kappa_per_bp: float | None = None,
    sigma_1s_bps: float | None = None,
) -> float:
    """Compute a post-only ALO price cushioned behind BBO using empirical ``kappa_per_bp``."""
    anchor = bid if side == "buy" else ask
    if kappa_per_bp is not None and math.isfinite(kappa_per_bp) and kappa_per_bp > 0.0:
        base_bps = 1.0 / max(float(kappa_per_bp), 0.25)
        vol_adj = 0.25 * float(sigma_1s_bps or 0.0) if (sigma_1s_bps is not None and math.isfinite(sigma_1s_bps)) else 0.0
        offset_bps = min(2.5, max(0.5, base_bps + vol_adj))
        if side == "buy":
            raw_px = anchor * (1.0 - offset_bps * 1e-4)
        else:
            raw_px = anchor * (1.0 + offset_bps * 1e-4)
    else:
        raw_px = anchor
    px = round_hl_price(raw_px, sz_decimals, side=side)
    # Never cross opposite BBO (post-only ALO safety)
    if side == "buy" and px >= ask:
        px = round_hl_price(bid, sz_decimals, side="buy")
    elif side == "sell" and px <= bid:
        px = round_hl_price(ask, sz_decimals, side="sell")
    return px


def _emit_sliced_alo_leg(
    coin: str,
    side: str,
    abs_delta_sz: float,
    limit_px: float,
    sz_decimals: int,
    *,
    reduce_only: bool,
    is_full_close: bool,
    max_child_usd: float,
    min_order_usd: float,
    ref_px: float | None = None,
    start_child_index: int = 0,
    top5_depth_usd: float | None = None,
    replenishment_half_life_sec: float = 2.0,
) -> list[PlannedOrder]:
    """Slice one pure-ALO leg into child orders, assigning exact remainder on full-close final slice."""
    if not (math.isfinite(abs_delta_sz) and abs_delta_sz > 0 and math.isfinite(limit_px) and limit_px > 0):
        return []
    eff_min_usd = 0.0 if is_full_close else float(min_order_usd)
    sizing_px = float(ref_px) if (ref_px is not None and math.isfinite(ref_px) and ref_px > 0) else limit_px
    total_sz = round_hl_size(abs_delta_sz, sz_decimals)
    if total_sz <= 0:
        return []
    delta_usd = abs_delta_sz * sizing_px
    if delta_usd < eff_min_usd:
        return []

    eff_max_child_usd = float(max_child_usd)
    rec_pause_sec = 0.0
    est_impact_bps = 0.0
    if top5_depth_usd is not None and math.isfinite(top5_depth_usd) and top5_depth_usd > 0.0:
        eff_max_child_usd, rec_pause_sec, est_impact_bps = compute_resilience_child_slice_plan(
            delta_usd,
            float(top5_depth_usd),
            replenishment_half_life_sec=replenishment_half_life_sec,
            base_max_child_usd=float(max_child_usd),
            min_order_usd=max(1.0, float(min_order_usd)),
        )

    n_slices = max(1, int(math.ceil(delta_usd / max(eff_max_child_usd, 1.0))))
    if is_full_close and n_slices > 1 and float(min_order_usd) > 0:
        # Hyperliquid only exempts reduceOnly < $10 when a SINGLE order closes 100% of the position;
        # cap slice count so every child slice meets min_order_usd (collapsing to 1 slice if < 2 * min_order_usd).
        max_valid_slices = max(1, int(math.floor((total_sz * limit_px) / float(min_order_usd))))
        n_slices = min(n_slices, max_valid_slices)
    base_slice_sz = round_hl_size(total_sz / n_slices, sz_decimals)
    if base_slice_sz <= 0 or (not is_full_close and base_slice_sz * limit_px < eff_min_usd):
        base_slice_sz = total_sz
        n_slices = 1
    if base_slice_sz <= 0 or (not is_full_close and base_slice_sz * limit_px < eff_min_usd):
        return []
    if n_slices <= 1:
        rec_pause_sec = 0.0

    out: list[PlannedOrder] = []
    if is_full_close and n_slices > 1:
        factor = 10 ** max(0, int(sz_decimals))
        total_lots = int(round(total_sz * factor))
        q_lots, r_lots = divmod(total_lots, n_slices)
        sum_prev_sz = 0.0
        for idx in range(n_slices):
            if idx < n_slices - 1:
                lots_i = q_lots + (1 if idx >= (n_slices - r_lots) and r_lots > 0 else 0)
                sz_i = lots_i / factor
                sum_prev_sz += sz_i
            else:
                sz_i = round_hl_size(max(0.0, total_sz - sum_prev_sz) + 1e-12, sz_decimals)
            if sz_i <= 0:
                continue
            out.append(
                PlannedOrder(
                    coin=coin,
                    side=side,
                    limit_px=limit_px,
                    sz=sz_i,
                    notional_usd=round(sz_i * limit_px, 2),
                    tif="Alo",
                    reduce_only=True,
                    child_index=start_child_index + len(out),
                    recommended_pause_sec=rec_pause_sec if len(out) > 0 else 0.0,
                    est_concave_impact_bps=est_impact_bps,
                )
            )
        return out

    for idx in range(n_slices):
        out.append(
            PlannedOrder(
                coin=coin,
                side=side,
                limit_px=limit_px,
                sz=base_slice_sz,
                notional_usd=round(base_slice_sz * limit_px, 2),
                tif="Alo",
                reduce_only=reduce_only,
                child_index=start_child_index + idx,
                recommended_pause_sec=rec_pause_sec if idx > 0 else 0.0,
                est_concave_impact_bps=est_impact_bps,
            )
        )
    return out


def _collared_reduce_only_px(
    side: str,
    bid: float,
    ask: float,
    sz_decimals: int,
    *,
    ref_px: float | None = None,
    max_collar_pct: float = 3.0,
    apply_collar: bool = True,
) -> float:
    """Passive ALO close price bounded within ``max_collar_pct`` of oracle when margin is healthy.

    Prevents a stop/de-risk close from dumping into an empty Testnet book 25-30% off fair value
    (e.g. WLFI) while remaining strictly post-only ALO (sell >= ask >= bid, buy <= bid <= ask).
    """
    raw_px = bid if side == "buy" else ask
    if (
        apply_collar
        and max_collar_pct > 0
        and ref_px is not None
        and math.isfinite(ref_px)
        and ref_px > 0
    ):
        collar_frac = max(0.0, float(max_collar_pct) / 100.0)
        if side == "sell":
            raw_px = max(raw_px, float(ref_px) * (1.0 - collar_frac))
        else:
            raw_px = min(raw_px, float(ref_px) * (1.0 + collar_frac))
    return round_hl_price(raw_px, sz_decimals, side=side)


def _passive_alo_limit_px(
    coin: str,
    side: str,
    bid: float,
    ask: float,
    spec: AssetSpec,
    *,
    notional_usd: float = 0.0,
    inventory_sz: float = 0.0,
    reduce_only: bool = False,
    ref_px: float | None = None,
    max_collar_pct: float = 3.0,
    apply_collar: bool = True,
    l2_book: tuple[list[tuple[float, float]], list[tuple[float, float]]] | None = None,
    now_ms: int | None = None,
) -> float | None:
    """Compute Post-Only ALO limit price via lazy A-S + T-KAN passive execution helper.

    Lazily imports ``compute_passive_execution_quote`` inside the function to prevent a
    top-level circular import with ``hl_mm_avellaneda_stoikov``.
    """
    from hl_quant.hl_mm_avellaneda_stoikov import compute_passive_execution_quote

    if bid is None or ask is None or isinstance(bid, bool) or isinstance(ask, bool):
        return None
    try:
        bid_f = float(bid)
        ask_f = float(ask)
    except (TypeError, ValueError):
        return None
    safe_ref_px: float | None = None
    if ref_px is not None and not isinstance(ref_px, bool):
        try:
            ref_cand = float(ref_px)
            if math.isfinite(ref_cand) and ref_cand > 0.0:
                safe_ref_px = ref_cand
        except (TypeError, ValueError):
            safe_ref_px = None
    mid = 0.5 * (bid_f + ask_f)
    if (
        not math.isfinite(bid_f)
        or not math.isfinite(ask_f)
        or not math.isfinite(mid)
        or bid_f <= 0.0
        or ask_f <= 0.0
        or bid_f > ask_f
        or mid <= 0.0
    ):
        return None
    spread_bps = ((ask_f - bid_f) / mid) * 10_000.0
    if not math.isfinite(spread_bps):
        return None
    eff_urgency = 1.0 if spread_bps <= 3.0 else 0.75
    quote = compute_passive_execution_quote(
        coin,
        side,
        l2_book=l2_book,
        best_bid=bid_f,
        best_ask=ask_f,
        reference_px=safe_ref_px,
        spec=spec,
        notional_usd=max(0.0, float(notional_usd)),
        inventory_sz=float(inventory_sz),
        urgency=eff_urgency,
        reduce_only=bool(reduce_only),
        now_ms=now_ms,
    )
    if quote.halt_reason is not None or not quote.post_only_safe or not math.isfinite(quote.limit_px) or quote.limit_px <= 0.0:
        return None
    px = float(quote.limit_px)
    if reduce_only and apply_collar and max_collar_pct > 0.0 and safe_ref_px is not None:
        collar_frac = max(0.0, float(max_collar_pct) / 100.0)
        if side == "sell":
            collared = max(px, safe_ref_px * (1.0 - collar_frac))
        else:
            collared = min(px, safe_ref_px * (1.0 + collar_frac))
        try:
            px = round_hl_price(collared, spec.sz_decimals, side=side)
        except ValueError:
            return None
        if (side == "buy" and px >= ask_f) or (side == "sell" and px <= bid_f):
            return None
    return px


def plan_rebalance_orders(
    account: AccountSnapshot,
    target_weights: dict[str, float],
    meta: dict[str, AssetSpec],
    bbo: dict[str, tuple[float, float, int]],
    limits: RiskLimits,
    *,
    funding_apr_by_coin: dict[str, float] | None = None,
    now_ms: int | None = None,
    exclude_coins: set[str] | None = None,
    reference_px: dict[str, float] | None = None,
    apply_exit_collar: bool = True,
    mm_calibration: dict[str, dict[str, float]] | None = None,
) -> list[PlannedOrder]:
    """Reconcile live Testnet positions vs target weights and emit sliced post-only ``ALO`` child orders.

    ``exclude_coins`` are coins owned by another engine on the shared address (e.g. MM inventory);
    their positions are left untouched even if they appear in ``target_weights``.
    Sign-reversing rebalances (``cur_sz * target_sz < 0``) are split into a ``reduce_only=True``
    close leg (``cur_sz -> 0``) plus a ``reduce_only=False`` open leg (``0 -> target_sz``) so entry
    gates never strand an existing opposite-sign position.
    """
    excluded = set(exclude_coins or ())
    blocked_upper = {str(c).strip().upper() for c in limits.blocked_coins if str(c).strip()}
    all_coins = sorted((set(account.positions_sz.keys()) | set(target_weights.keys())) - excluded)
    planned: list[PlannedOrder] = []
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    fund_map = funding_apr_by_coin or {}
    refs = reference_px or {}
    perp_eq = max(0.0, effective_perp_equity_usd(account))

    for coin in all_coins:
        if coin not in meta or coin not in bbo:
            continue
        spec = meta[coin]
        bbo_entry = bbo[coin]
        if not isinstance(bbo_entry, (tuple, list)) or len(bbo_entry) != 3:
            continue
        raw_bid, raw_ask, _ = bbo_entry
        if raw_bid is None or raw_ask is None or isinstance(raw_bid, bool) or isinstance(raw_ask, bool):
            continue
        try:
            bid = float(raw_bid)
            ask = float(raw_ask)
        except (TypeError, ValueError):
            continue
        mid = 0.5 * (bid + ask)
        if (
            not math.isfinite(bid)
            or not math.isfinite(ask)
            or not math.isfinite(mid)
            or bid <= 0.0
            or ask <= 0.0
            or bid > ask
            or mid <= 0.0
        ):
            continue
        raw_ref = refs.get(coin)
        coin_ref: float | None = None
        if raw_ref is not None and not isinstance(raw_ref, bool):
            try:
                ref_f = float(raw_ref)
                if math.isfinite(ref_f) and ref_f > 0.0:
                    coin_ref = ref_f
            except (TypeError, ValueError):
                coin_ref = None

        cur_sz = float(account.positions_sz.get(coin, 0.0))
        target_w = float(target_weights.get(coin, 0.0))
        if (spec.only_isolated and not limits.allow_only_isolated) or coin.strip().upper() in blocked_upper:
            # Skip opening isolated-only or denylisted markets; cleanly unwind if already held.
            target_w = 0.0
        target_sz = (perp_eq * target_w) / mid

        # Split sign-flip rebalances into (1) full reduce-only close to 0 + (2) fresh entry from 0.
        if abs(cur_sz) > 1e-12 and abs(target_sz) > 1e-12 and (cur_sz > 0) != (target_sz > 0):
            close_side = "sell" if cur_sz > 0 else "buy"
            close_px = _passive_alo_limit_px(
                coin,
                close_side,
                bid,
                ask,
                spec,
                notional_usd=abs(cur_sz) * mid,
                inventory_sz=cur_sz,
                reduce_only=True,
                ref_px=coin_ref,
                max_collar_pct=limits.max_exit_oracle_collar_pct,
                apply_collar=apply_exit_collar,
                now_ms=ts_ms,
            )
            close_orders: list[PlannedOrder] = []
            if close_px is not None:
                close_orders = _emit_sliced_alo_leg(
                    coin,
                    close_side,
                    abs(cur_sz),
                    close_px,
                    spec.sz_decimals,
                    reduce_only=True,
                    is_full_close=True,
                    max_child_usd=limits.max_child_usd,
                    min_order_usd=limits.min_order_usd,
                    ref_px=mid,
                    start_child_index=0,
                )
                planned.extend(close_orders)

            open_side = "buy" if target_sz > 0 else "sell"
            if open_side == "buy" and is_pre_settlement_neg_funding_trap(ts_ms, fund_map.get(coin, 0.0), limits):
                continue
            if is_funding_settlement_blackout(ts_ms, limits):
                continue
            cal_c = (mm_calibration or {}).get(coin.strip().upper()) if limits.use_kappa_alo_offset else None
            if cal_c is not None:
                open_px = compute_kappa_alo_passive_px(
                    open_side,
                    bid,
                    ask,
                    spec.sz_decimals,
                    kappa_per_bp=cal_c.get("kappa_per_bp"),
                    sigma_1s_bps=cal_c.get("empirical_sigma_1s_bps"),
                )
            else:
                open_px = _passive_alo_limit_px(
                    coin,
                    open_side,
                    bid,
                    ask,
                    spec,
                    notional_usd=abs(target_sz) * mid,
                    inventory_sz=0.0,
                    reduce_only=False,
                    ref_px=coin_ref,
                    now_ms=ts_ms,
                )
                if open_px is None:
                    continue
            planned.extend(
                _emit_sliced_alo_leg(
                    coin,
                    open_side,
                    abs(target_sz),
                    open_px,
                    spec.sz_decimals,
                    reduce_only=False,
                    is_full_close=False,
                    max_child_usd=limits.max_child_usd,
                    min_order_usd=limits.min_order_usd,
                    ref_px=mid,
                    start_child_index=len(close_orders),
                )
            )
            continue

        delta_sz = target_sz - cur_sz
        if abs(delta_sz) <= 1e-12:
            continue
        side = "buy" if delta_sz > 0 else "sell"
        reduce_only = (cur_sz > 0 and side == "sell" and target_sz >= -1e-12) or (
            cur_sz < 0 and side == "buy" and target_sz <= 1e-12
        )
        is_full_close = bool(reduce_only and abs(target_sz) <= 1e-12 and abs(cur_sz) > 1e-12)
        if side == "buy" and not reduce_only and is_pre_settlement_neg_funding_trap(ts_ms, fund_map.get(coin, 0.0), limits):
            # Defer naive pre-:00 long entry on extreme negative funding until after :00 unwind
            continue
        if not reduce_only and is_funding_settlement_blackout(ts_ms, limits):
            # Defer non-urgent ALO opens during 59:30-00:30 UTC settlement micro-volatility
            continue
        cal_c = (mm_calibration or {}).get(coin.strip().upper()) if (not reduce_only and limits.use_kappa_alo_offset) else None
        if cal_c is not None:
            limit_px = compute_kappa_alo_passive_px(
                side,
                bid,
                ask,
                spec.sz_decimals,
                kappa_per_bp=cal_c.get("kappa_per_bp"),
                sigma_1s_bps=cal_c.get("empirical_sigma_1s_bps"),
            )
        else:
            limit_px = _passive_alo_limit_px(
                coin,
                side,
                bid,
                ask,
                spec,
                notional_usd=abs(delta_sz) * mid,
                inventory_sz=cur_sz,
                reduce_only=reduce_only,
                ref_px=coin_ref,
                max_collar_pct=limits.max_exit_oracle_collar_pct,
                apply_collar=apply_exit_collar,
                now_ms=ts_ms,
            )
            if limit_px is None:
                continue
        planned.extend(
            _emit_sliced_alo_leg(
                coin,
                side,
                abs(delta_sz),
                limit_px,
                spec.sz_decimals,
                reduce_only=reduce_only,
                is_full_close=is_full_close,
                max_child_usd=limits.max_child_usd,
                min_order_usd=limits.min_order_usd,
                ref_px=mid,
                start_child_index=0,
            )
        )
    return planned


ORPHAN_MIN_CLOSE_USD = 0.0


def _orphan_close_px(
    side: str,
    bid: float | None,
    ask: float | None,
    ref_px: float | None,
    sz_decimals: int,
    *,
    max_oracle_slip_pct: float = 2.0,
) -> float | None:
    """Passive (post-only) closing price for a position whose book is one-sided or empty.

    Requires a finite positive ``ref_px`` (oracle) and bounds adverse slippage within
    ``max_oracle_slip_pct`` of the oracle so a rogue Testnet quote on a thin book can never drag
    an unwind order far away from fair value.
    """
    if ref_px is None or not math.isfinite(ref_px) or ref_px <= 0:
        return None
    max_adverse_frac = max(0.0, float(max_oracle_slip_pct) / 100.0)
    tick_frac = 1e-4
    if side == "sell":
        floor_px = ref_px * (1.0 - max_adverse_frac)
        preferred = ref_px
        if ask is not None and math.isfinite(ask) and ask >= floor_px:
            preferred = min(preferred, ask)
        px = round_hl_price(preferred, sz_decimals, side="sell")
        if bid is not None and math.isfinite(bid) and px <= bid:
            px = round_hl_price(bid * (1.0 + tick_frac), sz_decimals, side="sell")
            if px <= bid:
                return None
        if not math.isfinite(px) or px <= 0 or (px < floor_px and (bid is None or px <= bid)):
            return None
        return px
    ceil_px = ref_px * (1.0 + max_adverse_frac)
    preferred = ref_px
    if bid is not None and math.isfinite(bid) and bid <= ceil_px:
        preferred = max(preferred, bid)
    px = round_hl_price(preferred, sz_decimals, side="buy")
    if ask is not None and math.isfinite(ask) and px >= ask:
        px = round_hl_price(ask * (1.0 - tick_frac), sz_decimals, side="buy")
        if px >= ask:
            return None
    if not math.isfinite(px) or px <= 0 or (px > ceil_px and (ask is None or px >= ask)):
        return None
    return px


def plan_orphan_unwind_orders(
    account: AccountSnapshot,
    meta: dict[str, AssetSpec],
    bbo: dict[str, tuple[float, float, int]],
    book_tops: dict[str, BookTop] | None,
    reference_px: dict[str, float] | None,
    *,
    limits: RiskLimits = RiskLimits(),
    exclude_coins: set[str] | None = None,
    target_weights: dict[str, float] | None = None,
) -> list[PlannedOrder]:
    """Reduce-only ALO orders unwinding positions on coins that lack a two-sided Testnet book.

    The regular planner skips such coins, so without this they would never be reduced (orphans
    keep accruing funding and mark risk). ``target_weights`` holds the strategy's desired weight
    for such coins (if any): a holding of the same sign and within the desired size (valued at the
    oracle) is kept; only the excess is unwound, and opposite-sign / untargeted holdings are closed.
    """
    tops = book_tops or {}
    refs = reference_px or {}
    targets = target_weights or {}
    excluded = set(exclude_coins or ())
    perp_eq = max(0.0, effective_perp_equity_usd(account))
    planned: list[PlannedOrder] = []
    for coin in sorted(account.positions_sz):
        cur_sz = float(account.positions_sz.get(coin, 0.0) or 0.0)
        if abs(cur_sz) <= 1e-12 or coin in bbo or coin in excluded or coin not in meta:
            continue
        spec = meta[coin]
        bid, ask, _ = tops.get(coin, (None, None, 0))
        ref = refs.get(coin)
        ref_px = float(ref) if ref is not None and math.isfinite(float(ref)) and float(ref) > 0 else None
        if ref_px is None:
            continue  # require a valid oracle anchor before pricing an orphan unwind
        desired_w = float(targets.get(coin, 0.0) or 0.0)
        desired_sz = (perp_eq * desired_w / ref_px) if abs(desired_w) > 1e-12 else 0.0
        if desired_sz * cur_sz > 0:
            excess = abs(cur_sz) - abs(desired_sz)
            if excess <= 0:
                continue
        else:
            excess = abs(cur_sz)
        is_full_close = abs(desired_sz) <= 1e-12 or excess >= abs(cur_sz) - 1e-12
        side = "sell" if cur_sz > 0 else "buy"
        limit_px = _orphan_close_px(side, bid, ask, ref_px, spec.sz_decimals)
        if limit_px is None:
            continue
        planned.extend(
            _emit_sliced_alo_leg(
                coin,
                side,
                excess,
                limit_px,
                spec.sz_decimals,
                reduce_only=True,
                is_full_close=is_full_close,
                max_child_usd=limits.max_child_usd,
                min_order_usd=limits.min_order_usd,
                start_child_index=0,
            )
        )
    return planned


def orphan_residual_notional_usd(
    account: AccountSnapshot,
    meta: dict[str, AssetSpec],
    bbo: dict[str, tuple[float, float, int]],
    book_tops: dict[str, BookTop] | None,
    reference_px: dict[str, float] | None,
    *,
    limits: RiskLimits = RiskLimits(),
    exclude_coins: set[str] | None = None,
    target_weights: dict[str, float] | None = None,
    assume_unwinds_fill: bool = False,
) -> dict[str, float]:
    """Signed USD notional each unquoted position carries into gross-leverage & neutrality budgets.

    Passive ``Alo`` unwind orders placed on an unquoted/empty book (``coin not in bbo``) rest
    passively and do NOT fill immediately, so ``keep_frac = 1.0`` until ``clearinghouseState``
    confirms the position has actually decreased (preventing ``gross_leverage`` breaches when
    sizing new quoted entries alongside unquoted orphans).
    """
    planned: dict[str, float] = {}
    if assume_unwinds_fill:
        for o in plan_orphan_unwind_orders(
            account,
            meta,
            bbo,
            book_tops,
            reference_px,
            limits=limits,
            exclude_coins=exclude_coins,
            target_weights=target_weights,
        ):
            planned[o.coin] = planned.get(o.coin, 0.0) + o.sz
    out: dict[str, float] = {}
    for coin, cur_sz in account.positions_sz.items():
        cur = float(cur_sz or 0.0)
        if abs(cur) <= 1e-12 or coin in bbo:
            continue
        ref = float(reference_px[coin]) if (reference_px and coin in reference_px and reference_px[coin] is not None) else 0.0
        if math.isfinite(ref) and ref > 0.0:
            ntl = cur * ref
        else:
            raw_ntl = float(account.position_notional_usd.get(coin, 0.0) or 0.0)
            ntl = math.copysign(abs(raw_ntl), cur) if raw_ntl != 0.0 else 0.0
        keep_frac = max(0.0, 1.0 - planned.get(coin, 0.0) / abs(cur)) if assume_unwinds_fill else 1.0
        out[coin] = ntl * keep_frac
    return out


def load_logged_order_coins(
    audit_log_path: Path | None,
    *,
    min_ts_ms: int | None = None,
    max_age_ms: int | None = 24 * 3_600_000,
    now_ms: int | None = None,
) -> set[str]:
    """Collect recent coin symbols recorded in a live MM JSONL audit log (skipping dry-run & stale records)."""
    coins: set[str] = set()
    if audit_log_path is None or not audit_log_path.is_file():
        return coins
    cutoff_ms: int | None = None
    if min_ts_ms is not None:
        cutoff_ms = int(min_ts_ms)
    elif max_age_ms is not None and max_age_ms > 0:
        ref_now = int(now_ms if now_ms is not None else time.time() * 1000)
        cutoff_ms = ref_now - int(max_age_ms)
    for line in audit_log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict) or rec.get("mode") == "dry_run":
            continue
        if cutoff_ms is not None:
            rec_ts = safe_int(rec.get("ts_ms"))
            if rec_ts is None:
                if min_ts_ms is not None:
                    continue
            elif rec_ts < cutoff_ms:
                continue
        c = str(rec.get("coin") or "").strip()
        if c:
            coins.add(c)
    return coins


def load_logged_order_oids(audit_log_path: Path | None) -> set[int]:
    """Collect every order id recorded in a JSONL audit log (MM ``mm_audit.jsonl`` or executor log).

    Handles both executor records (``orders[].response`` / ``orders[].oid``) and flat MM records
    (top-level ``oid``); dry-run records are skipped because their ids are simulated.
    """
    oids: set[int] = set()
    if audit_log_path is None or not audit_log_path.is_file():
        return oids

    def _add(raw: Any) -> None:
        try:
            oid = int(raw)
        except (TypeError, ValueError):
            return
        if oid > 0:
            oids.add(oid)

    for line in audit_log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict) or rec.get("mode") == "dry_run":
            continue
        if rec.get("oid") is not None:
            _add(rec.get("oid"))
        for ord_rec in rec.get("orders") or []:
            if not isinstance(ord_rec, dict) or ord_rec.get("mode") == "dry_run":
                continue
            if ord_rec.get("oid") is not None:
                _add(ord_rec.get("oid"))
            statuses, err_msg = extract_hl_order_statuses(ord_rec.get("response") or {})
            if err_msg is not None:
                continue
            for st in statuses:
                if not isinstance(st, dict):
                    continue
                for key in ("resting", "filled"):
                    if isinstance(st.get(key), dict):
                        _add(st[key].get("oid"))
    return oids


def leverage_update_ok(upd: Any) -> bool:
    """True when a ``set_leverage`` adapter result reports success (top-level or SDK ``response``)."""
    if not isinstance(upd, dict) or upd.get("error"):
        return False
    resp = upd.get("response")
    return upd.get("status") == "ok" or (isinstance(resp, dict) and resp.get("status") == "ok")


# --------------------------------------------------------------------------- Adapters & Orchestrator


class DryRunAdapter:
    """Zero-network dry-run adapter that records every planned ALO order, cancel, and leverage update."""

    def __init__(self) -> None:
        self.placed: list[dict[str, Any]] = []
        self.modified: list[dict[str, Any]] = []
        self.cancelled: list[dict[str, Any]] = []
        self.leverage_updates: list[dict[str, Any]] = []
        self.scheduled_cancels: list[int | None] = []
        self.spot_transfers: list[dict[str, Any]] = []
        self._next_oid: int = 100_000

    def place_alo_order(self, order: PlannedOrder) -> dict[str, Any]:
        self._next_oid += 1
        rec = {
            "mode": "dry_run",
            "status": "simulated_alo",
            "oid": self._next_oid,
            "response": {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": self._next_oid}}]}}},
            **order.to_dict(),
        }
        self.placed.append(rec)
        return rec

    def place_bulk_alo_orders(self, orders: list[PlannedOrder]) -> list[dict[str, Any]]:
        if any(str(o.tif) != "Alo" for o in orders):
            raise ValueError("place_bulk_alo_orders requires a pure ALO batch (mixing GTC/IOC forfeits HyperCore mempool priority)")
        return [self.place_alo_order(o) for o in orders]

    def modify_bulk_alo_orders(self, modifications: list[tuple[int, PlannedOrder]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for oid, order in modifications:
            self._next_oid += 1
            rec = {
                "mode": "dry_run",
                "status": "simulated_modify",
                "prev_oid": int(oid),
                "oid": self._next_oid,
                "response": {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": self._next_oid}}]}}},
                **order.to_dict(),
            }
            self.modified.append(rec)
            out.append(rec)
        return out

    def place_ioc_order(self, order: PlannedOrder) -> dict[str, Any]:
        rec = {"mode": "dry_run", "status": "simulated_ioc", **{**order.to_dict(), "tif": "Ioc"}}
        self.placed.append(rec)
        return rec

    def cancel_all_open_orders(self, open_orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
        out = [
            {"mode": "dry_run", "status": "simulated_cancel", "oid": o.get("oid"), "coin": o.get("coin"), "fast": bool(fast)}
            for o in open_orders
        ]
        self.cancelled.extend(out)
        return out

    def set_leverage(self, coin: str, leverage: int, *, is_cross: bool) -> dict[str, Any]:
        rec = {"mode": "dry_run", "status": "ok", "coin": coin, "leverage": int(leverage), "is_cross": is_cross}
        self.leverage_updates.append(rec)
        return rec

    def schedule_cancel(self, trigger_time_ms: int | None) -> dict[str, Any]:
        self.scheduled_cancels.append(trigger_time_ms)
        return {"mode": "dry_run", "status": "ok", "time": trigger_time_ms}

    def transfer_spot_usdc_to_perps(
        self,
        amount_usd: float,
        *,
        available_spot_usdc_usd: float | None = None,
        spot_buffer_usd: float = DEFAULT_SPOT_USDC_BUFFER_USD,
    ) -> dict[str, Any]:
        """Dry-run no-op mirror of Testnet-only Spot USDC -> Perps usdClassTransfer."""
        amt = round(max(0.0, float(amount_usd)), 2) if math.isfinite(amount_usd) else 0.0
        buf = round(max(0.0, float(spot_buffer_usd)), 2) if math.isfinite(spot_buffer_usd) else DEFAULT_SPOT_USDC_BUFFER_USD
        rec = {
            "mode": "dry_run",
            "action": "usdClassTransfer",
            "to_perp": True,
            "testnet_url": TESTNET_API_URL,
            "amount_usd": amt,
            "available_spot_usdc_usd": round(float(available_spot_usdc_usd), 2) if available_spot_usdc_usd is not None else None,
            "spot_buffer_usd": buf,
            "status": "simulated_noop",
            "transferred": False,
        }
        self.spot_transfers.append(rec)
        return rec


def extract_hl_order_statuses(resp: Any) -> tuple[list[Any], str | None]:
    """Safely extract ``response.data.statuses`` from any Hyperliquid order/modify response.

    Hyperliquid returns ``{"status": "err", "response": "<error message>"}`` on rate-limits
    or wallet/action errors where ``response`` is a string rather than a dict.
    """
    if not isinstance(resp, dict):
        return [], f"invalid_response:{type(resp).__name__}"
    status = str(resp.get("status") or "")
    inner = resp.get("response")
    if status == "err" or isinstance(inner, str):
        err_msg = inner if isinstance(inner, str) else str(inner or "unknown_error")
        return [], err_msg
    if not isinstance(inner, dict):
        return [], None
    data = inner.get("data")
    if not isinstance(data, dict):
        return [], None
    statuses = data.get("statuses")
    return (statuses if isinstance(statuses, list) else []), None


class HyperliquidTestnetSDKAdapter:
    """Live Hyperliquid Testnet adapter via ``hyperliquid-python-sdk`` (hard-pinned to Testnet)."""

    def __init__(
        self,
        private_key: str,
        account_address: str,
        *,
        require_agent_wallet: bool = False,
    ) -> None:
        try:
            from eth_account import Account
            from hyperliquid.exchange import Exchange
        except ImportError as exc:
            raise RuntimeError("Install hyperliquid-python-sdk to submit live Testnet orders") from exc
        wallet = Account.from_key(private_key)
        self.signer_address = str(wallet.address).lower()
        self.account_address = str(account_address).lower()
        self.is_agent_wallet = self.signer_address != self.account_address
        if require_agent_wallet and not self.is_agent_wallet:
            raise ValueError(
                "Refusing live execution with master wallet key; configure a trade-only Hyperliquid API/Agent Wallet"
            )
        self.api_url = TESTNET_API_URL
        self._exchange = Exchange(wallet, base_url=TESTNET_API_URL, account_address=account_address, timeout=10.0)

    @staticmethod
    def _build_sdk_cloid(cloid_str: str | None) -> Any:
        if not cloid_str:
            return None
        try:
            from hyperliquid.utils.types import Cloid

            return Cloid.from_str(str(cloid_str))
        except Exception:
            return None

    def place_alo_order(self, order: PlannedOrder) -> dict[str, Any]:
        cloid_obj = self._build_sdk_cloid(order.cloid)
        if cloid_obj is not None:
            try:
                resp = self._exchange.order(
                    name=order.coin,
                    is_buy=(order.side == "buy"),
                    sz=order.sz,
                    limit_px=order.limit_px,
                    order_type={"limit": {"tif": "Alo"}},
                    reduce_only=order.reduce_only,
                    cloid=cloid_obj,
                )
            except TypeError:
                resp = self._exchange.order(
                    name=order.coin,
                    is_buy=(order.side == "buy"),
                    sz=order.sz,
                    limit_px=order.limit_px,
                    order_type={"limit": {"tif": "Alo"}},
                    reduce_only=order.reduce_only,
                )
        else:
            resp = self._exchange.order(
                name=order.coin,
                is_buy=(order.side == "buy"),
                sz=order.sz,
                limit_px=order.limit_px,
                order_type={"limit": {"tif": "Alo"}},
                reduce_only=order.reduce_only,
            )
        return {"mode": "testnet_live", "order": order.to_dict(), "response": resp}

    def place_ioc_order(self, order: PlannedOrder) -> dict[str, Any]:
        cloid_obj = self._build_sdk_cloid(order.cloid)
        if cloid_obj is not None:
            try:
                resp = self._exchange.order(
                    name=order.coin,
                    is_buy=(order.side == "buy"),
                    sz=order.sz,
                    limit_px=order.limit_px,
                    order_type={"limit": {"tif": "Ioc"}},
                    reduce_only=order.reduce_only,
                    cloid=cloid_obj,
                )
            except TypeError:
                resp = self._exchange.order(
                    name=order.coin,
                    is_buy=(order.side == "buy"),
                    sz=order.sz,
                    limit_px=order.limit_px,
                    order_type={"limit": {"tif": "Ioc"}},
                    reduce_only=order.reduce_only,
                )
        else:
            resp = self._exchange.order(
                name=order.coin,
                is_buy=(order.side == "buy"),
                sz=order.sz,
                limit_px=order.limit_px,
                order_type={"limit": {"tif": "Ioc"}},
                reduce_only=order.reduce_only,
            )
        return {"mode": "testnet_live", "order": {**order.to_dict(), "tif": "Ioc"}, "response": resp}

    def cancel_all_open_orders(self, open_orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
        reqs = [
            {"coin": str(o.get("coin") or ""), "oid": int(o["oid"])}
            for o in open_orders
            if o.get("coin") and o.get("oid") is not None
        ]
        if not reqs:
            return []
        # Official Hyperliquid SDK cancel/bulk_cancel uses canonical {"a": asset, "o": oid} L1 actions
        # prioritized in the HyperCore mempool; never inject non-standard action fields that break signing.
        if len(reqs) == 1:
            resp = self._exchange.cancel(reqs[0]["coin"], reqs[0]["oid"])
            return [{"mode": "testnet_live", "fast": bool(fast), "coin": reqs[0]["coin"], "oid": reqs[0]["oid"], "response": resp}]
        resp = self._exchange.bulk_cancel(reqs)
        return [{"mode": "testnet_live", "fast": bool(fast), "bulk_count": len(reqs), "requests": reqs, "response": resp}]

    def place_bulk_alo_orders(self, orders: list[PlannedOrder]) -> list[dict[str, Any]]:
        if not orders:
            return []
        # HyperCore mempool validators prioritize pure ALO batches; mixing GTC/IOC strips priority.
        if any(str(o.tif) != "Alo" for o in orders):
            raise ValueError("place_bulk_alo_orders requires a pure ALO batch (mixing GTC/IOC forfeits HyperCore mempool priority)")
        if len(orders) == 1:
            return [self.place_alo_order(orders[0])]
        reqs: list[dict[str, Any]] = []
        for o in orders:
            req: dict[str, Any] = {
                "coin": o.coin,
                "is_buy": o.side == "buy",
                "sz": o.sz,
                "limit_px": o.limit_px,
                "order_type": {"limit": {"tif": "Alo"}},
                "reduce_only": o.reduce_only,
            }
            cloid_obj = self._build_sdk_cloid(o.cloid)
            if cloid_obj is not None:
                req["cloid"] = cloid_obj
            reqs.append(req)
        resp = self._exchange.bulk_orders(reqs)
        statuses, err_msg = extract_hl_order_statuses(resp)
        out: list[dict[str, Any]] = []
        for idx, o in enumerate(orders):
            if err_msg is not None:
                item_resp: dict[str, Any] = {"status": "err", "response": err_msg}
            else:
                st = [statuses[idx]] if idx < len(statuses) else []
                item_resp = {"status": (resp or {}).get("status", "ok"), "response": {"data": {"statuses": st}}}
            out.append({"mode": "testnet_live", "order": o.to_dict(), "response": item_resp})
        return out

    def modify_bulk_alo_orders(self, modifications: list[tuple[int, PlannedOrder]]) -> list[dict[str, Any]]:
        if not modifications:
            return []
        reqs = [
            {
                "oid": int(oid),
                "order": {
                    "coin": o.coin,
                    "is_buy": o.side == "buy",
                    "sz": o.sz,
                    "limit_px": o.limit_px,
                    "order_type": {"limit": {"tif": "Alo"}},
                    "reduce_only": o.reduce_only,
                },
            }
            for oid, o in modifications
        ]
        resp = self._exchange.bulk_modify_orders_new(reqs)
        statuses, err_msg = extract_hl_order_statuses(resp)
        out: list[dict[str, Any]] = []
        for idx, (oid, o) in enumerate(modifications):
            if err_msg is not None:
                item_resp: dict[str, Any] = {"status": "err", "response": err_msg}
            else:
                st = [statuses[idx]] if idx < len(statuses) else []
                item_resp = {"status": (resp or {}).get("status", "ok"), "response": {"data": {"statuses": st}}}
            out.append({"mode": "testnet_live", "prev_oid": int(oid), "order": o.to_dict(), "response": item_resp})
        return out

    def set_leverage(self, coin: str, leverage: int, *, is_cross: bool) -> dict[str, Any]:
        resp = self._exchange.update_leverage(leverage=int(leverage), name=coin, is_cross=is_cross)
        return {"mode": "testnet_live", "coin": coin, "leverage": int(leverage), "is_cross": is_cross, "response": resp}

    def schedule_cancel(self, trigger_time_ms: int | None) -> dict[str, Any]:
        """Set or disarm Hyperliquid native exchange-side Dead Man's Switch."""
        resp = self._exchange.schedule_cancel(trigger_time_ms)
        return {"mode": "testnet_live", "time": trigger_time_ms, "response": resp}

    def transfer_spot_usdc_to_perps(
        self,
        amount_usd: float,
        *,
        available_spot_usdc_usd: float | None = None,
        spot_buffer_usd: float = DEFAULT_SPOT_USDC_BUFFER_USD,
    ) -> dict[str, Any]:
        """Explicit opt-in Testnet-only Spot USDC -> Perps ``usdClassTransfer`` (hard-pinned to Testnet)."""
        api_url = str(getattr(self, "api_url", TESTNET_API_URL) or "")
        exch_base = str(getattr(self._exchange, "base_url", "") or "")
        if api_url != TESTNET_API_URL or exch_base != TESTNET_API_URL:
            raise ValueError(
                f"transfer_spot_usdc_to_perps is hard-pinned to {TESTNET_API_URL} "
                f"(got api_url={api_url!r}, base_url={exch_base!r})"
            )
        if not math.isfinite(amount_usd) or amount_usd <= 0.0:
            raise ValueError(f"invalid transfer amount_usd={amount_usd!r}")
        buf = max(0.0, float(spot_buffer_usd)) if math.isfinite(spot_buffer_usd) else DEFAULT_SPOT_USDC_BUFFER_USD
        eff_amt = float(amount_usd)
        if available_spot_usdc_usd is not None:
            if not math.isfinite(available_spot_usdc_usd) or available_spot_usdc_usd <= buf:
                return {
                    "mode": "testnet_live",
                    "action": "usdClassTransfer",
                    "to_perp": True,
                    "testnet_url": TESTNET_API_URL,
                    "amount_usd": 0.0,
                    "available_spot_usdc_usd": round(float(available_spot_usdc_usd), 2) if math.isfinite(available_spot_usdc_usd) else 0.0,
                    "spot_buffer_usd": round(buf, 2),
                    "status": "skipped_below_spot_buffer",
                    "transferred": False,
                }
            eff_amt = min(eff_amt, available_spot_usdc_usd - buf)
        eff_amt = math.floor(eff_amt * 100.0 + 1e-9) / 100.0
        if eff_amt <= 0.0:
            return {
                "mode": "testnet_live",
                "action": "usdClassTransfer",
                "to_perp": True,
                "testnet_url": TESTNET_API_URL,
                "amount_usd": 0.0,
                "spot_buffer_usd": round(buf, 2),
                "status": "skipped_zero_amount",
                "transferred": False,
            }
        resp = self._exchange.usd_class_transfer(eff_amt, to_perp=True)
        ok = isinstance(resp, dict) and str(resp.get("status") or "").lower() == "ok"
        return {
            "mode": "testnet_live",
            "action": "usdClassTransfer",
            "to_perp": True,
            "testnet_url": TESTNET_API_URL,
            "amount_usd": round(eff_amt, 2),
            "available_spot_usdc_usd": round(float(available_spot_usdc_usd), 2) if available_spot_usdc_usd is not None else None,
            "spot_buffer_usd": round(buf, 2),
            "status": "ok" if ok else "err",
            "transferred": bool(ok),
            "response": resp,
        }


def load_high_water_mark(path: Path) -> float:
    """Read the persisted equity high-water mark (0.0 when none is stored yet)."""
    if not path.is_file():
        return 0.0
    try:
        value = float(json.loads(path.read_text()).get("high_water_mark_usd", 0.0))
    except (OSError, ValueError, TypeError, AttributeError):
        return 0.0
    return value if math.isfinite(value) and value > 0 else 0.0


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """PID- and thread-safe atomic JSON write with guaranteed cleanup on error."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


@contextmanager
def hwm_file_lock(path: Path) -> Iterator[None]:
    """Exclusive cross-process flock serializing executor and risk-probe updates to ``hl_testnet_hwm.json``."""
    lock_path = path.with_name(f".{path.name}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def save_high_water_mark(
    path: Path,
    value: float,
    *,
    net_external_flow_usd: float | None = None,
    last_equity_usd: float | None = None,
) -> None:
    payload: dict[str, Any] = {}
    if path.is_file():
        try:
            prev = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(prev, dict):
                if "reanchored_streak_ms" in prev:
                    payload["reanchored_streak_ms"] = prev["reanchored_streak_ms"]
                prev_hwm = float(prev.get("high_water_mark_usd") or 0.0)
                pre_reanchor = float(prev.get("pre_reanchor_hwm_usd") or 0.0)
                prev_flow_raw = prev.get("net_external_flow_usd")
                prev_flow = float(prev_flow_raw) if prev_flow_raw is not None and math.isfinite(float(prev_flow_raw)) else None
                prev_eq_raw = prev.get("last_equity_usd")
                prev_last_eq = float(prev_eq_raw) if prev_eq_raw is not None and math.isfinite(float(prev_eq_raw)) else None
                if pre_reanchor > 0.0 and prev_flow is not None and net_external_flow_usd is not None:
                    pre_reanchor = flow_adjusted_high_water_mark(
                        pre_reanchor,
                        prev_flow,
                        net_external_flow_usd,
                        current_equity_usd=last_equity_usd,
                        pre_flow_equity_usd=prev_last_eq,
                    )
                if prev_hwm > 0.0 and prev_flow is not None and net_external_flow_usd is not None:
                    prev_hwm = flow_adjusted_high_water_mark(
                        prev_hwm,
                        prev_flow,
                        net_external_flow_usd,
                        current_equity_usd=last_equity_usd,
                        pre_flow_equity_usd=prev_last_eq,
                    )
                # Clear stale re-anchor metadata once equity genuinely surpasses the flow-adjusted pre-reanchor peak.
                if float(value) <= max(prev_hwm, pre_reanchor) + 1e-6:
                    if pre_reanchor > 0.0:
                        payload["pre_reanchor_hwm_usd"] = float(pre_reanchor)
                    if "reanchored_at_ms" in prev:
                        payload["reanchored_at_ms"] = prev["reanchored_at_ms"]
        except (OSError, ValueError, TypeError):
            pass
    payload["high_water_mark_usd"] = float(value)
    if path.is_file():
        try:
            if prev_hwm > 0.0 and math.isfinite(prev_hwm):
                cur_val = float(value)
                payload["high_water_mark_usd"] = max(prev_hwm, cur_val) if (math.isfinite(cur_val) and cur_val > 0.0) else prev_hwm
        except (NameError, ValueError, TypeError):
            pass
    if net_external_flow_usd is not None and math.isfinite(net_external_flow_usd):
        payload["net_external_flow_usd"] = float(net_external_flow_usd)
    if last_equity_usd is not None and math.isfinite(last_equity_usd) and last_equity_usd > 0.0:
        payload["last_equity_usd"] = float(last_equity_usd)
    _atomic_write_json(path, payload)


def load_hwm_net_flow(path: Path) -> float | None:
    """Cumulative external USDC flow recorded alongside the high-water mark (``None`` if never stored)."""
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text())
        value = raw.get("net_external_flow_usd") if isinstance(raw, dict) else None
        return float(value) if value is not None and math.isfinite(float(value)) else None
    except (OSError, ValueError, TypeError):
        return None


def load_hwm_last_equity(path: Path) -> float | None:
    """Last observed oracle-adjusted equity stored alongside the HWM (``None`` if never stored)."""
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        value = raw.get("last_equity_usd") if isinstance(raw, dict) else None
        val_f = float(value) if value is not None else float("nan")
        return val_f if math.isfinite(val_f) and val_f > 0.0 else None
    except (OSError, ValueError, TypeError):
        return None


def hwm_persist_allowed(cur_net_flow_usd: float | None, stored_net_flow_usd: float | None) -> bool:
    """Whether a freshly ratcheted HWM may be saved this cycle.

    While flow tracking is active (a baseline is stored) but the ledger is unreadable, a peak
    ratcheted now may already include a deposit the baseline has not seen; saving it would add the
    same deposit again on recovery (false drawdown -> kill-switch). Legacy files keep saving.
    """
    return not (cur_net_flow_usd is None and stored_net_flow_usd is not None)


def flow_adjusted_high_water_mark(
    stored_hwm: float,
    prev_net_flow_usd: float | None,
    cur_net_flow_usd: float | None,
    *,
    current_equity_usd: float | None = None,
    pre_flow_equity_usd: float | None = None,
) -> float:
    """Adjust the HWM for external capital moved since it was stored.

    * Deposits (``delta >= 0``) add dollar-for-dollar (``stored_hwm + delta``) so fresh capital is
      never treated as trading profit.
    * Withdrawals (``delta < 0``, ``W = -delta``):
      - When ``pre_flow_equity_usd`` (recorded before the withdrawal) is known and ``> W``, scales
        by ``(pre_flow_equity_usd - W) / pre_flow_equity_usd`` so BOTH pre-withdrawal percentage
        drawdown AND any subsequent post-withdrawal trading loss are measured accurately without
        canceling ``E_now`` out of ``drawdown_pct``.
      - Otherwise when ``current_equity_usd`` is positive, scales by
        ``current_equity_usd / (current_equity_usd + W)``.
      - Otherwise falls back to ``max(0.0, stored_hwm + delta)``.
    """
    if stored_hwm <= 0 or prev_net_flow_usd is None or cur_net_flow_usd is None:
        return stored_hwm
    delta = cur_net_flow_usd - prev_net_flow_usd
    if not math.isfinite(delta):
        return stored_hwm
    if abs(delta) <= 1e-12:
        return stored_hwm
    if delta >= 0.0:
        return max(0.0, stored_hwm + delta)
    withdrawal = -delta
    if pre_flow_equity_usd is not None and math.isfinite(pre_flow_equity_usd) and pre_flow_equity_usd > withdrawal:
        return max(0.0, stored_hwm * ((pre_flow_equity_usd - withdrawal) / pre_flow_equity_usd))
    if current_equity_usd is not None and math.isfinite(current_equity_usd) and current_equity_usd > 0:
        pre_withdrawal_eq = current_equity_usd + withdrawal
        if pre_withdrawal_eq > 0:
            return max(0.0, stored_hwm * (current_equity_usd / pre_withdrawal_eq))
    return max(0.0, stored_hwm + delta)


def _is_drawdown_flatten_record(rec: dict[str, Any]) -> bool:
    if rec.get("status") != "kill_switch_triggered" or rec.get("derisk_mode") != "flatten":
        return False
    violations = rec.get("violations")
    if not isinstance(violations, list) or not violations:
        return False
    return any(isinstance(v, str) and v.startswith("drawdown_limit:") for v in violations)


def reanchor_hwm_after_flatten(
    hwm_path: Path,
    audit_log_path: Path,
    *,
    stored_hwm: float,
    oracle_equity_usd: float,
    gross_notional_usd: float,
    now_ms: int,
    net_external_flow_usd: float | None = None,
    cooldown_hours: float = 4.0,
    persist: bool = True,
) -> tuple[float, bool]:
    """Re-anchor HWM to ``oracle_equity_usd`` after a completed drawdown flatten + cooldown.

    Once ``flatten`` has closed positions to flat (``gross_notional_usd <= max(5, 1% equity)``)
    and an unbroken ``drawdown_limit`` flatten streak has cooled down for ``>= cooldown_hours``,
    re-anchors the HWM to ``oracle_equity_usd`` at most once per ``streak_start_ms`` so the
    executor is not permanently wedged in ``kill_switch_triggered`` forever.
    """
    if (
        stored_hwm <= 0
        or not math.isfinite(oracle_equity_usd)
        or oracle_equity_usd <= 0
        or not math.isfinite(gross_notional_usd)
        or gross_notional_usd > max(5.0, 0.01 * oracle_equity_usd)
        or audit_log_path is None
        or not audit_log_path.is_file()
    ):
        return stored_hwm, False

    live_records: list[dict[str, Any]] = []
    try:
        lines = audit_log_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return stored_hwm, False
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if (
            isinstance(rec, dict)
            and rec.get("mode") != "dry_run"
            and rec.get("event") != "spot_to_perp_collateral_transfer"
            and (
                "violations" in rec
                or "derisk_mode" in rec
                or "placed_count" in rec
                or "drawdown_pct" in rec
            )
        ):
            live_records.append(rec)

    if not live_records or not _is_drawdown_flatten_record(live_records[-1]):
        return stored_hwm, False

    streak_start_ms: int | None = None
    for idx in range(len(live_records) - 1, -1, -1):
        rec = live_records[idx]
        if not _is_drawdown_flatten_record(rec):
            break
        ts_val = safe_int(rec.get("ts_ms"))
        if ts_val is not None and ts_val > 0:
            streak_start_ms = ts_val if streak_start_ms is None else min(streak_start_ms, ts_val)

    if streak_start_ms is None or (int(now_ms) - streak_start_ms) < float(cooldown_hours) * 3_600_000.0:
        return stored_hwm, False

    existing_pre_reanchor = 0.0
    if hwm_path.is_file():
        try:
            existing = json.loads(hwm_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                if safe_int(existing.get("reanchored_streak_ms")) == streak_start_ms:
                    return stored_hwm, False
                raw_pre = existing.get("pre_reanchor_hwm_usd")
                if raw_pre is not None and math.isfinite(float(raw_pre)) and float(raw_pre) > 0:
                    existing_pre_reanchor = float(raw_pre)
                    ex_flow = existing.get("net_external_flow_usd")
                    ex_eq = existing.get("last_equity_usd")
                    if ex_flow is not None and net_external_flow_usd is not None:
                        existing_pre_reanchor = flow_adjusted_high_water_mark(
                            existing_pre_reanchor,
                            float(ex_flow),
                            net_external_flow_usd,
                            current_equity_usd=oracle_equity_usd,
                            pre_flow_equity_usd=float(ex_eq) if ex_eq is not None else None,
                        )
        except (OSError, ValueError, TypeError):
            pass

    new_hwm = float(oracle_equity_usd)
    if persist:
        payload: dict[str, Any] = {
            "high_water_mark_usd": new_hwm,
            "last_equity_usd": new_hwm,
            "pre_reanchor_hwm_usd": float(max(stored_hwm, existing_pre_reanchor)),
            "reanchored_at_ms": int(now_ms),
            "reanchored_streak_ms": int(streak_start_ms),
        }
        if net_external_flow_usd is not None and math.isfinite(net_external_flow_usd):
            payload["net_external_flow_usd"] = float(net_external_flow_usd)
        _atomic_write_json(hwm_path, payload)
    return new_hwm, True


_CANCEL_GONE_MARKERS = ("already canceled", "already cancelled", "filled", "never placed")


def cancelled_orders_count(records: list[dict[str, Any]]) -> int:
    """Count individual open orders whose cancellation verifiably succeeded (or were already gone)."""
    total = 0
    for rec in records:
        if not isinstance(rec, dict) or rec.get("error"):
            continue
        reqs = rec.get("requests") if isinstance(rec.get("requests"), list) else None
        if rec.get("mode") == "dry_run":
            total += len(reqs) if reqs is not None else 1
            continue
        statuses, err_msg = extract_hl_order_statuses(rec.get("response"))
        if err_msg is not None:
            continue
        n_expected = len(reqs) if reqs is not None else 1
        for idx in range(n_expected):
            st = statuses[idx] if idx < len(statuses) else None
            if st == "success":
                total += 1
            elif isinstance(st, dict) and st.get("error"):
                if any(m in str(st.get("error")).lower() for m in _CANCEL_GONE_MARKERS):
                    total += 1
    return total


def cancel_failed_coins(records: list[dict[str, Any]], requested: list[dict[str, Any]]) -> set[str]:
    """Coins whose cancel request did not verifiably succeed.

    Parses Hyperliquid ``cancel`` / ``bulkCancel`` responses (``response.data.statuses`` aligned
    with the request order). An error saying the order is already gone (filled / cancelled) counts
    as success; any other error, a missing status, or a transport error counts as failure so the
    caller does not stack new exposure on top of an order that may still rest.
    """
    failed: set[str] = set()
    covered: set[str] = set()
    for rec in records:
        if not isinstance(rec, dict):
            continue
        if rec.get("mode") == "dry_run":
            covered.add(str(rec.get("coin") or ""))
            continue
        reqs = rec.get("requests") if isinstance(rec.get("requests"), list) else [{"coin": rec.get("coin"), "oid": rec.get("oid")}]
        coins = [str((r or {}).get("coin") or "") for r in reqs]
        covered.update(coins)
        if rec.get("error"):
            failed.update(coins)
            continue
        statuses, err_msg = extract_hl_order_statuses(rec.get("response"))
        if err_msg is not None:
            failed.update(coins)
            continue
        for idx, coin in enumerate(coins):
            st = statuses[idx] if idx < len(statuses) else None
            if st == "success":
                continue
            if isinstance(st, dict) and st.get("error"):
                if any(m in str(st.get("error")).lower() for m in _CANCEL_GONE_MARKERS):
                    continue
            failed.add(coin)
    # Requested coins without any record (e.g. adapter returned nothing) are unverified too.
    failed.update(str(o.get("coin") or "") for o in requested if str(o.get("coin") or "") not in covered)
    failed.discard("")
    return failed


def _effective_entry_oracle_dev_cap(coin: str, limits: RiskLimits) -> float:
    """Return effective entry oracle deviation cap (%) accounting for LIQUID_MAJOR_COINS allowance."""
    base_cap = float(limits.max_entry_oracle_dev_pct)
    if base_cap <= 0.0:
        return 0.0
    major_dev = float(limits.max_major_entry_oracle_dev_pct)
    if major_dev > 0.0 and str(coin or "").strip().upper() in LIQUID_MAJOR_COINS:
        return max(base_cap, major_dev)
    return base_cap


def oracle_band_blocked_coins(
    bbo: dict[str, tuple[float, float, int]], reference_px: dict[str, float] | None, limits: RiskLimits
) -> set[str]:
    """Coins whose book mid deviates from the oracle reference by more than the applicable oracle band."""
    out: set[str] = set()
    if not reference_px or limits.max_entry_oracle_dev_pct <= 0:
        return out
    for coin, (bid, ask, _) in bbo.items():
        ref = reference_px.get(coin)
        mid = 0.5 * (bid + ask)
        if ref is None or not (math.isfinite(float(ref)) and float(ref) > 0) or mid <= 0:
            continue
        coin_dev_cap = _effective_entry_oracle_dev_cap(coin, limits)
        if abs(mid / float(ref) - 1.0) * 100.0 > coin_dev_cap:
            out.add(coin)
    return out


def evaluate_testnet_l2_liquidity_filters(
    bbo: dict[str, tuple[float, float, int]],
    limits: RiskLimits,
    *,
    book_depth_usd: dict[str, BookDepthUSD] | None = None,
    order_notional_by_coin: dict[str, float] | None = None,
) -> dict[str, list[str]]:
    """Evaluate LIVE Testnet L2 spread & top-5 depth filters and return ``{coin: [reason, ...]}``.

    Explicit rejection reason codes:
    * ``testnet_l2_spread_exceeded`` when BBO spread > ``limits.max_entry_spread_bps`` (default 15.0 bps)
    * ``testnet_l2_depth_insufficient`` when bid or ask top-5 L2 depth < required USD depth (default $5,000)
    """
    reasons: dict[str, list[str]] = {}
    order_ntls = order_notional_by_coin or {}
    for coin, (bid, ask, _) in bbo.items():
        coin_reasons: list[str] = []
        mid = 0.5 * (bid + ask)
        if not (math.isfinite(bid) and math.isfinite(ask) and bid > 0.0 and ask >= bid and math.isfinite(mid) and mid > 0.0):
            coin_reasons.append("testnet_l2_spread_exceeded")
            if book_depth_usd is not None:
                coin_reasons.append("testnet_l2_depth_insufficient")
            reasons[coin] = coin_reasons
            continue
        if limits.max_entry_spread_bps > 0:
            spread_bps = ((ask - bid) / mid) * 10_000.0
            if not math.isfinite(spread_bps) or spread_bps > limits.max_entry_spread_bps + 1e-9:
                coin_reasons.append("testnet_l2_spread_exceeded")
        if book_depth_usd is not None and (
            limits.min_entry_top5_depth_usd > 0 or limits.min_entry_depth_order_mult > 0
        ):
            if coin not in book_depth_usd:
                coin_reasons.append("testnet_l2_depth_insufficient")
            else:
                bid_d, ask_d = book_depth_usd[coin]
                ord_ntl = max(0.0, float(order_ntls.get(coin, 0.0) or 0.0))
                req_depth = max(
                    float(limits.min_entry_top5_depth_usd),
                    ord_ntl * max(0.0, float(limits.min_entry_depth_order_mult)),
                )
                if req_depth > 0 and (
                    not math.isfinite(bid_d)
                    or not math.isfinite(ask_d)
                    or bid_d + 1e-9 < req_depth
                    or ask_d + 1e-9 < req_depth
                ):
                    coin_reasons.append("testnet_l2_depth_insufficient")
        if coin_reasons:
            reasons[coin] = coin_reasons
    return reasons


def thin_book_blocked_coins(
    bbo: dict[str, tuple[float, float, int]],
    limits: RiskLimits,
    *,
    book_depth_usd: dict[str, BookDepthUSD] | None = None,
    order_notional_by_coin: dict[str, float] | None = None,
) -> set[str]:
    """Coins whose two-sided book is too wide or too shallow to open new exposure safely."""
    return set(
        evaluate_testnet_l2_liquidity_filters(
            bbo,
            limits,
            book_depth_usd=book_depth_usd,
            order_notional_by_coin=order_notional_by_coin,
        ).keys()
    )


def allowlist_blocked_coins(
    coins: Iterable[str],
    limits: RiskLimits,
) -> set[str]:
    """Coins outside ``limits.allowed_entry_coins`` (empty allowlist allows all coins)."""
    allowed_upper = {
        str(c).strip().upper()
        for c in limits.allowed_entry_coins
        if str(c).strip() and str(c).strip().upper() not in {"*", "ALL"}
    }
    if not allowed_upper:
        return set()
    return {str(c) for c in coins if str(c).strip() and str(c).strip().upper() not in allowed_upper}


def toxic_asset_blocked_coins(
    coins: Iterable[str],
    asset_ctxs: dict[str, Any] | None,
    limits: RiskLimits,
    *,
    funding_apr_by_coin: dict[str, float] | None = None,
) -> set[str]:
    """Coins in ``limits.blocked_coins`` or breaching toxic-asset / liquidity entry thresholds."""
    out: set[str] = set()
    coin_list = list(coins)
    blocked_upper = {str(c).strip().upper() for c in limits.blocked_coins if str(c).strip()}
    for coin in coin_list:
        if str(coin).strip().upper() in blocked_upper:
            out.add(coin)
    max_fund = float(limits.max_abs_funding_apr_pct or 0.0)
    max_prem = float(limits.max_abs_premium_bps or 0.0)
    min_vol = float(limits.min_entry_day_vol_usd or 0.0)
    min_oi = float(limits.min_entry_oi_usd or 0.0)
    if max_fund <= 0.0 and max_prem <= 0.0 and min_vol <= 0.0 and min_oi <= 0.0:
        return out
    ctxs = asset_ctxs or {}
    f_map = funding_apr_by_coin or {}
    for coin in coin_list:
        if coin in out:
            continue
        ctx = ctxs.get(coin)
        if max_fund > 0.0:
            raw_f = f_map.get(coin)
            if raw_f is None and ctx is not None:
                raw_f = ctx.get("funding_apr_pct") if isinstance(ctx, dict) else getattr(ctx, "funding_apr_pct", None)
                if raw_f is None:
                    raw_h = ctx.get("funding") if isinstance(ctx, dict) else getattr(ctx, "funding", None)
                    if raw_h is not None:
                        try:
                            fh = float(raw_h)
                            if math.isfinite(fh):
                                raw_f = fh * 8760.0 * 100.0
                        except (TypeError, ValueError):
                            raw_f = None
            if raw_f is not None and math.isfinite(float(raw_f)) and abs(float(raw_f)) > max_fund:
                out.add(coin)
                continue
        if ctx is None:
            if asset_ctxs is not None and (min_vol > 0.0 or min_oi > 0.0):
                # Fail-closed when market contexts are supplied (including empty {}) but coin lacks volume/OI telemetry
                out.add(coin)
            continue
        prem = ctx.get("premium_bps") if isinstance(ctx, dict) else getattr(ctx, "premium_bps", None)
        if max_prem > 0.0 and prem is not None and math.isfinite(float(prem)) and abs(float(prem)) > max_prem:
            out.add(coin)
            continue
        vol = ctx.get("day_ntl_vlm_usd") if isinstance(ctx, dict) else getattr(ctx, "day_ntl_vlm_usd", None)
        if min_vol > 0.0:
            if vol is None or not math.isfinite(float(vol)) or float(vol) < min_vol:
                out.add(coin)
                continue
        oi = ctx.get("open_interest_usd") if isinstance(ctx, dict) else getattr(ctx, "open_interest_usd", None)
        if min_oi > 0.0:
            if oi is None or not math.isfinite(float(oi)) or float(oi) < min_oi:
                out.add(coin)
                continue
    return out


def liquidity_whitelist_blocked_coins(
    coins: Iterable[str],
    bbo: dict[str, tuple[float, float, int]],
    asset_ctxs: dict[str, Any] | None,
    limits: RiskLimits,
    *,
    book_depth_usd: dict[str, BookDepthUSD] | None = None,
    order_notional_by_coin: dict[str, float] | None = None,
    funding_apr_by_coin: dict[str, float] | None = None,
    reference_px: dict[str, float] | None = None,
) -> set[str]:
    """Fail-closed liquidity whitelist enforcing 24h volume/OI, top-5 L2 depth, spread, oracle band, and denylist."""
    coin_set = {str(c) for c in coins if str(c)}
    scoped_bbo = {c: bbo[c] for c in coin_set if c in bbo}
    blocked = set(toxic_asset_blocked_coins(coin_set, asset_ctxs, limits, funding_apr_by_coin=funding_apr_by_coin))
    blocked |= thin_book_blocked_coins(
        scoped_bbo,
        limits,
        book_depth_usd=book_depth_usd,
        order_notional_by_coin=order_notional_by_coin,
    )
    blocked |= oracle_band_blocked_coins(scoped_bbo, reference_px, limits)
    if book_depth_usd is not None and (
        limits.min_entry_top5_depth_usd > 0 or limits.min_entry_depth_order_mult > 0
    ):
        for c in coin_set:
            if c not in book_depth_usd:
                blocked.add(c)
    return blocked


def _load_coin_sl_cooldowns(path: Path | None, now_ms: int) -> dict[str, int]:
    if path is None or not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, int] = {}
    for k, v in raw.items():
        coin = str(k or "").strip()
        try:
            until_ms = int(v)
        except (TypeError, ValueError):
            continue
        if coin and until_ms > now_ms:
            out[coin] = until_ms
    return out


def _save_coin_sl_cooldowns(path: Path, cooldowns: dict[str, int]) -> None:
    _atomic_write_json(path, {str(k): int(v) for k, v in sorted(cooldowns.items())})


def _accepted_notional_usd(orders: list[PlannedOrder], records: list[dict[str, Any]]) -> float:
    return round(sum(o.notional_usd for o, r in zip(orders, records, strict=False) if _order_record_succeeded(r)), 2)


def _order_record_succeeded(rec: Any) -> bool:
    """Return True when an adapter order record was accepted (resting or filled, not rejected/errored)."""
    if not isinstance(rec, dict):
        return False
    if rec.get("status") == "err" or rec.get("error"):
        return False
    resp = rec.get("response")
    if resp is None:
        return True
    statuses, err_msg = extract_hl_order_statuses(resp)
    if err_msg is not None:
        return False
    if isinstance(resp, dict) and "response" in resp and not statuses:
        return False
    if any(isinstance(st, dict) and st.get("error") for st in statuses):
        return False
    return True


def _extract_ioc_filled_sz(resp: object) -> tuple[float, bool]:
    """Extract confirmed filled base-asset size from raw SDK or adapter-wrapped IOC responses.

    Returns ``(filled_sz, has_exchange_statuses)`` where ``has_exchange_statuses`` is ``True``
    when the response carries a Hyperliquid ``response.data.statuses`` payload (distinguishing
    real exchange 0-fill IOC expiries from simplified dry-run/mock records).
    """
    if not isinstance(resp, dict):
        return 0.0, False
    candidate: Any = resp
    inner = resp.get("response")
    if isinstance(inner, dict) and isinstance(inner.get("response"), dict):
        candidate = inner
    statuses, err_msg = extract_hl_order_statuses(candidate)
    if err_msg is not None:
        return 0.0, True
    if not statuses:
        has_container = isinstance(candidate, dict) and isinstance(candidate.get("response"), dict) and isinstance(
            candidate["response"].get("data"), dict
        )
        return 0.0, has_container
    tot = 0.0
    for st in statuses:
        if isinstance(st, dict) and isinstance(st.get("filled"), dict):
            tot += max(0.0, _safe_finite_float((st["filled"] or {}).get("totalSz"), 0.0))
    return tot, True


def _is_post_only_cross_rejection(resp: dict[str, Any]) -> bool:
    """Return True when a Hyperliquid ALO response indicates a post-only BBO cross rejection."""
    blob = json.dumps(resp, default=str).lower()
    return (
        "post only" in blob
        or "post-only" in blob
        or "immediately matched" in blob
        or "alo_would_cross" in blob
        or "would have immediately matched" in blob
    )


def _step_order_passive_one_tick(order: PlannedOrder, spec: AssetSpec | None) -> PlannedOrder | None:
    """Return a strictly more passive pure-ALO copy stepped 1 tick away from touch (buy down, sell up)."""
    sz_dec = spec.sz_decimals if spec is not None else 2
    px = float(order.limit_px)
    if not (math.isfinite(px) and px > 0.0):
        return None
    # One minimal price step consistent with HL 5-sig-fig / (6 - sz_decimals) tick grid
    max_dec = max(0, 6 - int(sz_dec))
    dec_step = 10.0 ** (-max_dec)
    sig_exp = int(math.floor(math.log10(px))) - 4
    sig_step = 10.0 ** sig_exp
    tick = max(dec_step, sig_step)
    raw_px = (px - tick) if order.side == "buy" else (px + tick)
    if raw_px <= 0.0:
        return None
    try:
        new_px = round_hl_price(raw_px, sz_dec, side=order.side)
    except ValueError:
        return None
    if (order.side == "buy" and new_px >= px) or (order.side == "sell" and new_px <= px):
        return None
    return PlannedOrder(
        coin=order.coin,
        side=order.side,
        limit_px=new_px,
        sz=order.sz,
        notional_usd=round(order.sz * new_px, 2),
        tif="Alo",
        reduce_only=order.reduce_only,
        child_index=order.child_index,
        recommended_pause_sec=order.recommended_pause_sec,
        est_concave_impact_bps=order.est_concave_impact_bps,
    )


def _submit_alo_orders(
    adapter: Any,
    orders: list[PlannedOrder],
    *,
    meta: dict[str, AssetSpec] | None = None,
    retry_post_only_cross: bool = True,
) -> list[dict[str, Any]]:
    """Submit pure ALO batch via ``place_bulk_alo_orders`` when available, with pure-ALO 1-tick passive retry on post-only crosses."""
    if not orders:
        return []

    def _submit_once(batch: list[PlannedOrder]) -> list[dict[str, Any]]:
        if hasattr(adapter, "place_bulk_alo_orders"):
            try:
                resps = adapter.place_bulk_alo_orders(batch)
                if isinstance(resps, list) and len(resps) == len(batch):
                    return resps
            except Exception as exc:
                err_str = f"{type(exc).__name__}: {exc}"
                return [
                    {"order": o.to_dict(), "status": "err", "response": {"status": "err", "response": err_str}}
                    for o in batch
                ]
        out_single: list[dict[str, Any]] = []
        for o in batch:
            try:
                out_single.append(adapter.place_alo_order(o))
            except Exception as exc:
                err_str = f"{type(exc).__name__}: {exc}"
                out_single.append({"order": o.to_dict(), "status": "err", "response": {"status": "err", "response": err_str}})
        return out_single

    resps = _submit_once(orders)
    if retry_post_only_cross and len(resps) == len(orders):
        retry_indices: list[int] = []
        retry_batch: list[PlannedOrder] = []
        for idx, (ord_i, resp_i) in enumerate(zip(orders, resps, strict=True)):
            if isinstance(resp_i, dict) and _is_post_only_cross_rejection(resp_i):
                stepped = _step_order_passive_one_tick(ord_i, (meta or {}).get(ord_i.coin))
                if stepped is not None:
                    retry_indices.append(idx)
                    retry_batch.append(stepped)
        if retry_batch:
            retry_resps = _submit_once(retry_batch)
            for idx, r_new in zip(retry_indices, retry_resps, strict=False):
                resps[idx] = r_new
    return resps


def _execute_two_leg_sequential(
    adapter: Any,
    surviving: list[PlannedOrder],
    orphan_unwinds: list[PlannedOrder],
    *,
    account: AccountSnapshot,
    meta: dict[str, AssetSpec],
    bbo: dict[str, tuple[float, float, int]],
    limits: RiskLimits,
    order_liquidity_key: Callable[[PlannedOrder], tuple[int, float]],
    fetch_account_fn: Callable[[], AccountSnapshot],
    fetch_bbo_fn: Callable[[list[str]], dict[str, tuple[float, float, int]]] | None = None,
    fetch_reference_px_fn: Callable[[], dict[str, float]] | None = None,
    fetch_book_depth_fn: Callable[[list[str]], dict[str, BookDepthUSD]] | None = None,
    reference_px: dict[str, float] | None = None,
    book_depth_usd: dict[str, BookDepthUSD] | None = None,
    now_ms: int = 0,
    eff_target_weights: dict[str, float] | None = None,
    high_water_mark_usd: float = 0.0,
    capital_base_usd: float | None = None,
    eff_data_root: Path | None = None,
    pair_groups: Sequence[dict[str, float]] | None = None,
    foreign_coins: set[str] | None = None,
    foreign_oids: set[int] | None = None,
    sibling_open_orders_by_subaccount: dict[str, list[dict[str, Any]]] | None = None,
    own_subaccount: str = "",
    poll_interval_s: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> tuple[list[PlannedOrder], list[dict[str, Any]], dict[str, Any]]:
    """Execute reduce-only closes immediately, then pair entry legs sequentially (illiquid -> liquid).

    For each paired entry unit ``(leg_a, leg_b)`` where ``leg_a`` is less liquid than ``leg_b``:
    1. Revalidate quote freshness (``max_stale_feed_sec``), oracle band, and L2 spread/depth before
       subsequent units or delayed hedge submissions (refreshing market data when fetchers exist).
    2. Submit ``leg_a`` pure-ALO orders only and establish an entry-only baseline (zeroing opposite-
       sign baselines so sign-reversing reduce-only closes are never miscounted as entry fills).
    3. Poll ``fetch_account_fn`` up to ``limits.two_leg_first_leg_timeout_s`` for fill confirmation.
    4. Cancel any remaining unfilled ``leg_a`` resting orders and re-read account state.
    5. If ``leg_a`` had zero fill, skip ``leg_b`` completely (zero residual delta). Otherwise refresh
       & revalidate market data, scale ``leg_b`` proportionally to ``leg_a``'s confirmed filled
       notional, and submit ``leg_b`` pure-ALO.
    """
    foreign = set(foreign_coins or ())
    f_oids = set(foreign_oids or ())
    ro_orders = [o for o in surviving if o.reduce_only] + list(orphan_unwinds)
    entry_orders = [o for o in surviving if not o.reduce_only]

    submitted: list[PlannedOrder] = []
    placed: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []

    if ro_orders:
        ro_resps = _submit_alo_orders(adapter, ro_orders, meta=meta)
        submitted.extend(ro_orders)
        placed.extend(ro_resps)

    if not entry_orders:
        return submitted, placed, {"enabled": True, "units": 0, "events": events}

    cur_bbo: dict[str, tuple[float, float, int]] = dict(bbo)
    cur_ref_px: dict[str, float] = dict(reference_px or {})
    cur_depth: dict[str, BookDepthUSD] | None = dict(book_depth_usd) if book_depth_usd is not None else None
    cycle_start_mono = monotonic_fn()
    cycle_start_ms = int(now_ms if now_ms > 0 else time.time() * 1000)

    def _current_now_ms() -> int:
        return cycle_start_ms + int(max(0.0, monotonic_fn() - cycle_start_mono) * 1000.0)

    def _order_ntl(o: PlannedOrder) -> float:
        if o.coin in cur_bbo:
            mid = 0.5 * (float(cur_bbo[o.coin][0]) + float(cur_bbo[o.coin][1]))
            if mid > 0.0:
                return abs(float(o.sz)) * mid
        return abs(float(o.notional_usd))

    def _leg_liq_score(orders: list[PlannedOrder]) -> tuple[float, float]:
        liqs = [float(order_liquidity_key(o)[1]) for o in orders]
        return (min(liqs) if liqs else float("inf"), sum(liqs))

    def _refresh_and_validate_orders(
        orders: list[PlannedOrder],
        *,
        refresh_market: bool,
    ) -> tuple[list[PlannedOrder], list[str]]:
        """Refresh quotes/oracle/depth when requested and validate freshness + market gates."""
        nonlocal cur_depth
        coins = sorted({o.coin for o in orders})
        if not coins:
            return [], []
        if refresh_market and fetch_bbo_fn is not None:
            try:
                fresh_bbo = fetch_bbo_fn(coins)
                if isinstance(fresh_bbo, dict):
                    for c_k in coins:
                        if c_k in fresh_bbo:
                            cur_bbo[c_k] = fresh_bbo[c_k]
                        else:
                            cur_bbo.pop(c_k, None)
            except Exception:
                return [], ["bbo_refresh_failed"]
            if fetch_reference_px_fn is not None:
                try:
                    fresh_ref = fetch_reference_px_fn()
                    if isinstance(fresh_ref, dict) and fresh_ref:
                        cur_ref_px.update(fresh_ref)
                except Exception:
                    return [], ["reference_px_refresh_failed"]
            if fetch_book_depth_fn is not None:
                try:
                    fresh_d = fetch_book_depth_fn(coins)
                    if isinstance(fresh_d, dict):
                        if cur_depth is None:
                            cur_depth = {}
                        for c_k in coins:
                            if c_k in fresh_d:
                                cur_depth[c_k] = fresh_d[c_k]
                            else:
                                cur_depth.pop(c_k, None)
                except Exception:
                    return [], ["book_depth_refresh_failed"]

        eval_now_ms = _current_now_ms()
        reasons: list[str] = []
        sub_bbo: dict[str, tuple[float, float, int]] = {}
        for c_k in coins:
            if c_k not in cur_bbo:
                reasons.append(f"missing_quote:{c_k}")
                continue
            bid_k, ask_k, q_ts = cur_bbo[c_k]
            if not (math.isfinite(bid_k) and math.isfinite(ask_k) and bid_k > 0.0 and ask_k > bid_k):
                reasons.append(f"invalid_bbo:{c_k}")
                continue
            if limits.max_stale_feed_sec > 0.0 and int(q_ts or 0) > 0:
                age_s = (eval_now_ms - int(q_ts)) / 1000.0
                if age_s > float(limits.max_stale_feed_sec):
                    reasons.append(f"stale_feed:{c_k}({age_s:.1f}s>{limits.max_stale_feed_sec:.1f}s)")
                    continue
            sub_bbo[c_k] = (bid_k, ask_k, int(q_ts))
        if reasons:
            return [], reasons

        o_blocked = oracle_band_blocked_coins(sub_bbo, cur_ref_px if cur_ref_px else None, limits)
        if o_blocked:
            return [], [f"oracle_band:{c_k}" for c_k in sorted(o_blocked)]

        ntl_by_coin: dict[str, float] = {}
        for o in orders:
            ntl_by_coin[o.coin] = ntl_by_coin.get(o.coin, 0.0) + _order_ntl(o)
        l2_rej = evaluate_testnet_l2_liquidity_filters(
            sub_bbo,
            limits,
            book_depth_usd=cur_depth,
            order_notional_by_coin=ntl_by_coin,
        )
        if l2_rej:
            return [], [f"l2_liquidity:{c_k}:{','.join(rs)}" for c_k, rs in sorted(l2_rej.items())]

        if not refresh_market or fetch_bbo_fn is None:
            return list(orders), []

        # Re-price passive post-only ALO orders to the refreshed BBO AND re-slice through
        # _emit_sliced_alo_leg so higher refreshed prices NEVER bypass limits.max_child_usd.
        grouped_totals: dict[tuple[str, str, bool], float] = {}
        grouped_order: list[tuple[str, str, bool]] = []
        for o in orders:
            gk = (o.coin, o.side, bool(o.reduce_only))
            if gk not in grouped_totals:
                grouped_order.append(gk)
                grouped_totals[gk] = float(o.sz)
            else:
                grouped_totals[gk] += float(o.sz)
        repriced: list[PlannedOrder] = []
        for c_k, side_k, is_ro_k in grouped_order:
            spec = meta.get(c_k)
            if spec is None or c_k not in sub_bbo:
                return [], [f"missing_meta_or_bbo:{c_k}"]
            bid_k, ask_k, _ = sub_bbo[c_k]
            fresh_px = round_hl_price(bid_k if side_k == "buy" else ask_k, spec.sz_decimals, side=side_k)
            tot_sz_k = grouped_totals[(c_k, side_k, is_ro_k)]
            resliced = _emit_sliced_alo_leg(
                c_k,
                side_k,
                tot_sz_k,
                fresh_px,
                spec.sz_decimals,
                reduce_only=is_ro_k,
                is_full_close=False,
                max_child_usd=limits.max_child_usd,
                min_order_usd=limits.min_order_usd,
                start_child_index=0,
                ref_px=fresh_px,
            )
            if not resliced:
                return [], [f"repriced_below_min_order:{c_k}"]
            repriced.extend(resliced)
        return repriced, []

    # Build atomic two-leg units from disjoint pair_groups first, then group remaining two-sided entries.
    units: list[tuple[list[PlannedOrder], list[PlannedOrder], str]] = []
    consumed_indices: set[int] = set()
    if pair_groups:
        coin_pair_freq: dict[str, int] = {}
        valid_pws: list[dict[str, float]] = []
        for pw in pair_groups:
            if not isinstance(pw, dict):
                continue
            pw_coins = [c for c, w in pw.items() if c not in foreign and abs(float(w or 0.0)) > 1e-9]
            if len(pw_coins) >= 2:
                valid_pws.append(pw)
                for c in pw_coins:
                    coin_pair_freq[c] = coin_pair_freq.get(c, 0) + 1
        for pw in valid_pws:
            pw_coins = [c for c, w in pw.items() if c not in foreign and abs(float(w or 0.0)) > 1e-9]
            if any(coin_pair_freq.get(c, 0) > 1 for c in pw_coins):
                continue
            pw_idxs = [i for i, o in enumerate(entry_orders) if i not in consumed_indices and o.coin in pw_coins]
            if not pw_idxs:
                continue
            pw_buys = [i for i in pw_idxs if entry_orders[i].side == "buy"]
            pw_sells = [i for i in pw_idxs if entry_orders[i].side == "sell"]
            if not (pw_buys and pw_sells):
                continue
            buy_ords = [entry_orders[i] for i in pw_buys]
            sell_ords = [entry_orders[i] for i in pw_sells]
            if _leg_liq_score(buy_ords) <= _leg_liq_score(sell_ords):
                units.append((buy_ords, sell_ords, "/".join(sorted(pw_coins))))
            else:
                units.append((sell_ords, buy_ords, "/".join(sorted(pw_coins))))
            consumed_indices.update(pw_idxs)

    rem_entries = [o for i, o in enumerate(entry_orders) if i not in consumed_indices]
    rem_buys = [o for o in rem_entries if o.side == "buy"]
    rem_sells = [o for o in rem_entries if o.side == "sell"]
    if rem_buys and rem_sells:
        if _leg_liq_score(rem_buys) <= _leg_liq_score(rem_sells):
            units.append((rem_buys, rem_sells, "basket"))
        else:
            units.append((rem_sells, rem_buys, "basket"))
        rem_entries = []
    elif rem_entries:
        # Unpaired single-sided remaining entries (already delta-guarded by EXEC-10): submit directly.
        rem_resps = _submit_alo_orders(adapter, rem_entries, meta=meta)
        submitted.extend(rem_entries)
        placed.extend(rem_resps)

    ro_coins = {o.coin for o in ro_orders}
    cur_acct = fetch_account_fn() if ro_orders else account
    timeout_s = max(0.0, float(limits.two_leg_first_leg_timeout_s))
    poll_s = max(0.05, float(poll_interval_s))

    for unit_idx, (leg_a, leg_b, unit_label) in enumerate(units):
        leg_a_coins = sorted({o.coin for o in leg_a})
        leg_b_coins = sorted({o.coin for o in leg_b})
        unit_coins = sorted(set(leg_a_coins) | set(leg_b_coins))

        # Revalidate account risk, global circuit breaker, quote freshness, and oracle/L2 gates
        # before starting any subsequent entry unit (or whenever time has elapsed since cycle start).
        unit_elapsed_s = max(0.0, monotonic_fn() - cycle_start_mono)
        if unit_idx > 0 or unit_elapsed_s > 0.0:
            cur_acct = fetch_account_fn()
            eval_now_ms = _current_now_ms()
            if eff_data_root is not None:
                from hl_quant.hl_circuit_breaker import is_entries_halted

                cb_halted_u, cb_reason_u = is_entries_halted(eff_data_root, now_ms=eval_now_ms)
                if cb_halted_u:
                    events.append(
                        {
                            "unit": unit_label,
                            "phase": "skipped_account_risk_or_circuit_breaker",
                            "first_leg_coins": leg_a_coins,
                            "second_leg_coins": leg_b_coins,
                            "reasons": [f"global_circuit_breaker:{cb_reason_u}"],
                            "fill_ratio": 0.0,
                        }
                    )
                    continue

            repriced_a, val_reasons_a = _refresh_and_validate_orders(leg_a, refresh_market=True)
            repriced_b, val_reasons_b = (
                _refresh_and_validate_orders(leg_b, refresh_market=True)
                if not val_reasons_a
                else ([], [])
            )
            val_reasons = val_reasons_a + val_reasons_b
            if val_reasons or not repriced_a or not repriced_b:
                events.append(
                    {
                        "unit": unit_label,
                        "phase": "skipped_stale_or_dislocated_market",
                        "first_leg_coins": leg_a_coins,
                        "second_leg_coins": leg_b_coins,
                        "reasons": val_reasons,
                        "fill_ratio": 0.0,
                    }
                )
                continue

            unit_check_bbo = {c: cur_bbo[c] for c in unit_coins if c in cur_bbo}
            unit_check_targets = {
                c: float((eff_target_weights or {}).get(c, 0.0) or 0.0) for c in unit_coins
            }
            unit_risk_violations = check_kill_switch(
                cur_acct,
                unit_check_targets,
                unit_check_bbo,
                limits,
                high_water_mark_usd=high_water_mark_usd,
                now_ms=_current_now_ms(),
                retained_coins=foreign,
                capital_base_usd=capital_base_usd,
            )
            if unit_risk_violations:
                events.append(
                    {
                        "unit": unit_label,
                        "phase": "skipped_account_risk_or_circuit_breaker",
                        "first_leg_coins": leg_a_coins,
                        "second_leg_coins": leg_b_coins,
                        "reasons": unit_risk_violations,
                        "fill_ratio": 0.0,
                    }
                )
                continue
            leg_a = repriced_a
            leg_b = repriced_b

        expected_signed_sz: dict[str, float] = {}
        for o in leg_a:
            expected_signed_sz[o.coin] = expected_signed_sz.get(o.coin, 0.0) + (o.sz if o.side == "buy" else -o.sz)

        # Entry-only position baseline: on sign-reversing rebalances (opposite-sign existing position
        # or reduce-only close on the same coin), movement back toward 0.0 belongs to closing the old
        # position and MUST NOT be counted as filling the new entry leg.
        entry_base_pos: dict[str, float] = {}
        for c_a, exp_sz in expected_signed_sz.items():
            raw_pos = float(cur_acct.positions_sz.get(c_a, 0.0) or 0.0)
            if (raw_pos * exp_sz < 0.0) or (c_a in ro_coins and raw_pos * exp_sz <= 0.0):
                entry_base_pos[c_a] = 0.0
            else:
                entry_base_pos[c_a] = raw_pos

        planned_a_ntl = sum(_order_ntl(o) for o in leg_a)
        planned_b_ntl = sum(_order_ntl(o) for o in leg_b)

        resps_a = _submit_alo_orders(adapter, leg_a, meta=meta)
        submitted.extend(leg_a)
        placed.extend(resps_a)
        ok_a = sum(1 for r in resps_a if _order_record_succeeded(r))
        if ok_a == 0 or planned_a_ntl <= 1e-9:
            events.append(
                {
                    "unit": unit_label,
                    "phase": "first_leg_rejected_skip_second",
                    "first_leg_coins": leg_a_coins,
                    "second_leg_coins": leg_b_coins,
                    "fill_ratio": 0.0,
                }
            )
            continue

        def _leg_a_fill_ratio(snap: AccountSnapshot) -> float:
            filled_ntl = 0.0
            for c_a, exp_sz in expected_signed_sz.items():
                if abs(exp_sz) <= 1e-12:
                    continue
                cur_sz = float(snap.positions_sz.get(c_a, 0.0) or 0.0)
                delta = cur_sz - entry_base_pos.get(c_a, 0.0)
                prog = max(0.0, min(abs(exp_sz), delta if exp_sz > 0 else -delta))
                px = 0.5 * (cur_bbo[c_a][0] + cur_bbo[c_a][1]) if c_a in cur_bbo else next(
                    (o.limit_px for o in leg_a if o.coin == c_a), 0.0
                )
                filled_ntl += prog * px
            return max(0.0, min(1.0, filled_ntl / max(planned_a_ntl, 1e-9)))

        def _resting_entry_orders(snap: AccountSnapshot) -> list[dict[str, Any]]:
            return [
                o
                for o in snap.open_orders
                if str(o.get("coin") or "") in leg_a_coins
                and safe_int(o.get("oid")) not in f_oids
                and not bool(o.get("reduceOnly"))
            ]

        start_t = monotonic_fn()
        cur_acct = fetch_account_fn()
        fill_ratio = _leg_a_fill_ratio(cur_acct)
        while fill_ratio < 0.99:
            elapsed = monotonic_fn() - start_t
            resting_a = _resting_entry_orders(cur_acct)
            if elapsed >= timeout_s or not resting_a:
                break
            sleep_fn(min(poll_s, max(0.0, timeout_s - elapsed)))
            cur_acct = fetch_account_fn()
            fill_ratio = _leg_a_fill_ratio(cur_acct)

        cancel_unconfirmed = False
        if fill_ratio < 0.99:
            resting_a = _resting_entry_orders(cur_acct)
            if resting_a:
                try:
                    adapter.cancel_all_open_orders(resting_a, fast=True)
                except Exception:
                    cancel_unconfirmed = True
                cur_acct = fetch_account_fn()
                fill_ratio = _leg_a_fill_ratio(cur_acct)
                if _resting_entry_orders(cur_acct):
                    cancel_unconfirmed = True

        if fill_ratio <= 1e-6:
            events.append(
                {
                    "unit": unit_label,
                    "phase": "first_leg_unfilled_cancelled",
                    "first_leg_coins": leg_a_coins,
                    "second_leg_coins": leg_b_coins,
                    "fill_ratio": 0.0,
                    "first_leg_cancel_unconfirmed": cancel_unconfirmed,
                }
            )
            continue

        # Never finalize a partial second-leg hedge while an unfilled remainder of the first leg is
        # still resting uncancelled on the book (otherwise a later fill on the remainder creates
        # unhedged exposure after reconciliation sees 0 net delta). Defer to reconciliation to
        # confirm cancellation and protect the existing partial fill.
        if cancel_unconfirmed and fill_ratio < 0.99:
            events.append(
                {
                    "unit": unit_label,
                    "phase": "first_leg_cancel_unconfirmed_skip_second",
                    "first_leg_coins": leg_a_coins,
                    "second_leg_coins": leg_b_coins,
                    "fill_ratio": round(fill_ratio, 4),
                    "first_leg_cancel_unconfirmed": True,
                }
            )
            continue

        # Refresh & revalidate market data before submitting the delayed second leg.
        waited_s = max(0.0, monotonic_fn() - start_t)
        if waited_s > 0.0 or unit_idx > 0:
            validated_b, b_val_reasons = _refresh_and_validate_orders(leg_b, refresh_market=True)
            if b_val_reasons or not validated_b:
                events.append(
                    {
                        "unit": unit_label,
                        "phase": "second_leg_skipped_stale_or_dislocated",
                        "first_leg_coins": leg_a_coins,
                        "second_leg_coins": leg_b_coins,
                        "fill_ratio": round(fill_ratio, 4),
                        "reasons": b_val_reasons,
                        "first_leg_cancel_unconfirmed": cancel_unconfirmed,
                    }
                )
                continue
            leg_b = validated_b
            planned_b_ntl = sum(_order_ntl(o) for o in leg_b)

        # Scale second leg proportionally to actual filled notional of first leg.
        if fill_ratio >= 0.99:
            scaled_b = list(leg_b)
        else:
            b_scale = (
                min(1.0, (planned_a_ntl * fill_ratio) / max(planned_b_ntl, 1e-9)) if planned_b_ntl > 0.0 else fill_ratio
            )
            coin_side_totals: dict[tuple[str, str], tuple[float, float]] = {}
            coin_side_order: list[tuple[str, str]] = []
            for o in leg_b:
                k = (o.coin, o.side)
                if k not in coin_side_totals:
                    coin_side_order.append(k)
                    coin_side_totals[k] = (o.sz, o.limit_px)
                else:
                    prev_sz, lpx = coin_side_totals[k]
                    coin_side_totals[k] = (prev_sz + o.sz, lpx)
            scaled_b = []
            for c_b, side_b in coin_side_order:
                if c_b not in meta:
                    continue
                tot_sz, lpx = coin_side_totals[(c_b, side_b)]
                mid_b = 0.5 * (cur_bbo[c_b][0] + cur_bbo[c_b][1]) if c_b in cur_bbo else lpx
                scaled_b.extend(
                    _emit_sliced_alo_leg(
                        c_b,
                        side_b,
                        tot_sz * b_scale,
                        lpx,
                        meta[c_b].sz_decimals,
                        reduce_only=False,
                        is_full_close=False,
                        max_child_usd=limits.max_child_usd,
                        min_order_usd=limits.min_order_usd,
                        start_child_index=0,
                        ref_px=mid_b,
                    )
                )

        expected_signed_sz_b: dict[str, float] = {}
        for o in leg_b:
            expected_signed_sz_b[o.coin] = expected_signed_sz_b.get(o.coin, 0.0) + (o.sz if o.side == "buy" else -o.sz)
        entry_base_pos_b: dict[str, float] = {}
        for c_b, exp_sz_b in expected_signed_sz_b.items():
            raw_pos_b = float(cur_acct.positions_sz.get(c_b, 0.0) or 0.0)
            if (raw_pos_b * exp_sz_b < 0.0) or (c_b in ro_coins and raw_pos_b * exp_sz_b <= 0.0):
                entry_base_pos_b[c_b] = 0.0
            else:
                entry_base_pos_b[c_b] = raw_pos_b

        if scaled_b:
            resps_b = _submit_alo_orders(adapter, scaled_b, meta=meta)
            submitted.extend(scaled_b)
            placed.extend(resps_b)
            events.append(
                {
                    "unit": unit_label,
                    "phase": "second_leg_submitted",
                    "first_leg_coins": leg_a_coins,
                    "second_leg_coins": leg_b_coins,
                    "fill_ratio": round(fill_ratio, 4),
                    "second_leg_orders": len(scaled_b),
                    "first_leg_cancel_unconfirmed": cancel_unconfirmed,
                }
            )
        else:
            events.append(
                {
                    "unit": unit_label,
                    "phase": "second_leg_below_min_order",
                    "first_leg_coins": leg_a_coins,
                    "second_leg_coins": leg_b_coins,
                    "fill_ratio": round(fill_ratio, 4),
                    "first_leg_cancel_unconfirmed": cancel_unconfirmed,
                }
            )

        # Bounded IOC hedge/completion fallback: if paired ALO partial fill leaves unhedged delta > 1.5%
        # of slot notional, cancel any resting leg_b ALO orders and submit a separate canonical IOC
        # hedge or reduce_only order (never mixing IOC into place_bulk_alo_orders).
        def _leg_filled_ntl(
            snap: AccountSnapshot,
            exp_map: dict[str, float],
            base_map: dict[str, float],
            leg_orders: list[PlannedOrder],
        ) -> float:
            tot = 0.0
            for c_l, exp_sz_l in exp_map.items():
                if abs(exp_sz_l) <= 1e-12:
                    continue
                cur_sz_l = float(snap.positions_sz.get(c_l, 0.0) or 0.0)
                delta_l = cur_sz_l - base_map.get(c_l, 0.0)
                prog_l = max(0.0, min(abs(exp_sz_l), delta_l if exp_sz_l > 0 else -delta_l))
                px_l = 0.5 * (cur_bbo[c_l][0] + cur_bbo[c_l][1]) if c_l in cur_bbo else next(
                    (o.limit_px for o in leg_orders if o.coin == c_l), 0.0
                )
                tot += prog_l * px_l
            return tot

        slot_notional = max(planned_a_ntl, planned_b_ntl, 1e-9)
        if hasattr(adapter, "place_ioc_order") and slot_notional > 1e-6:
            def _post_trade_imbalance_usd(acct_snap: AccountSnapshot) -> float:
                imb = 0.0
                seen_imb_coins: set[str] = set()
                for o_imb in list(leg_a) + list(leg_b):
                    if o_imb.coin in seen_imb_coins or o_imb.coin not in cur_bbo:
                        continue
                    seen_imb_coins.add(o_imb.coin)
                    b_i, a_i, _ = cur_bbo[o_imb.coin]
                    mid_i = 0.5 * (b_i + a_i)
                    if mid_i <= 0.0:
                        continue
                    base_i = float(entry_base_pos.get(o_imb.coin, entry_base_pos_b.get(o_imb.coin, 0.0)) or 0.0)
                    exp_i = float(expected_signed_sz.get(o_imb.coin, 0.0) or 0.0) + float(expected_signed_sz_b.get(o_imb.coin, 0.0) or 0.0)
                    intended_sz_i = base_i + exp_i
                    cur_sz_i = float(acct_snap.positions_sz.get(o_imb.coin, 0.0) or 0.0)
                    imb += (cur_sz_i - intended_sz_i) * mid_i
                return imb

            if scaled_b:
                second_timeout_s = max(0.0, float(limits.two_leg_second_leg_timeout_s))
                mid_shift_bps_cap = max(0.0, float(limits.leg_chase_mid_shift_bps))
                cur_acct = fetch_account_fn()
                resting_b = [
                    o
                    for o in cur_acct.open_orders
                    if str(o.get("coin") or "") in leg_b_coins
                    and safe_int(o.get("oid")) not in f_oids
                    and not bool(o.get("reduceOnly"))
                ]
                if second_timeout_s > 0.0 and resting_b:
                    init_mid_b = {
                        c_b: 0.5 * (cur_bbo[c_b][0] + cur_bbo[c_b][1])
                        for c_b in leg_b_coins
                        if c_b in cur_bbo and (cur_bbo[c_b][0] + cur_bbo[c_b][1]) > 0.0
                    }
                    b_start = monotonic_fn()
                    while resting_b and abs(_post_trade_imbalance_usd(cur_acct)) > 0.015 * slot_notional:
                        elapsed_b = monotonic_fn() - b_start
                        if elapsed_b >= second_timeout_s:
                            break
                        if fetch_bbo_fn is not None and init_mid_b and mid_shift_bps_cap > 0.0:
                            fresh_bbo_b = fetch_bbo_fn(sorted(init_mid_b.keys()))
                            for c_b, m0 in init_mid_b.items():
                                if c_b in fresh_bbo_b:
                                    cur_bbo[c_b] = fresh_bbo_b[c_b]
                                    m1 = 0.5 * (fresh_bbo_b[c_b][0] + fresh_bbo_b[c_b][1])
                                    if m0 > 0.0 and m1 > 0.0:
                                        shift_bps = abs(m1 - m0) / m0 * 10_000.0
                                        if shift_bps >= mid_shift_bps_cap:
                                            events.append(
                                                {
                                                    "unit": unit_label,
                                                    "phase": "second_leg_mid_shift_triggered",
                                                    "coin": c_b,
                                                    "shift_bps": round(shift_bps, 4),
                                                    "limit_bps": mid_shift_bps_cap,
                                                }
                                            )
                                            resting_b = []
                                            break
                            if not resting_b:
                                break
                        step_b = min(poll_s if poll_s > 0.0 else 0.1, max(0.01, second_timeout_s - elapsed_b))
                        sleep_fn(step_b)
                        cur_acct = fetch_account_fn()
                        resting_b = [
                            o
                            for o in cur_acct.open_orders
                            if str(o.get("coin") or "") in leg_b_coins
                            and safe_int(o.get("oid")) not in f_oids
                            and not bool(o.get("reduceOnly"))
                        ]
                elif resting_b and poll_s > 0.0:
                    sleep_fn(min(poll_s, max(0.05, timeout_s * 0.25)))
                    cur_acct = fetch_account_fn()

            def _ioc_passes_stp(ord_cand: PlannedOrder) -> bool:
                if not sibling_open_orders_by_subaccount:
                    return True
                from hl_quant.hl_portfolio_netting import check_subaccount_stp_conflicts

                kept, conflicts = check_subaccount_stp_conflicts(
                    [ord_cand],
                    sibling_open_orders_by_subaccount,
                    own_subaccount=own_subaccount,
                )
                if conflicts or not kept:
                    events.append(
                        {
                            "unit": unit_label,
                            "phase": "ioc_stp_blocked",
                            "coin": ord_cand.coin,
                            "side": ord_cand.side,
                            "limit_px": ord_cand.limit_px,
                            "conflicts": len(conflicts),
                        }
                    )
                    return False
                return True

            unhedged_delta_usd = _post_trade_imbalance_usd(cur_acct)
            if abs(unhedged_delta_usd) > 0.015 * slot_notional:
                resting_b = [
                    o
                    for o in cur_acct.open_orders
                    if str(o.get("coin") or "") in leg_b_coins
                    and safe_int(o.get("oid")) not in f_oids
                    and not bool(o.get("reduceOnly"))
                ]
                still_resting_b: list[dict[str, Any]] = []
                if resting_b:
                    try:
                        adapter.cancel_all_open_orders(resting_b, fast=True)
                    except Exception:
                        pass
                    cur_acct = fetch_account_fn()
                    unhedged_delta_usd = _post_trade_imbalance_usd(cur_acct)
                    still_resting_b = [
                        o
                        for o in cur_acct.open_orders
                        if str(o.get("coin") or "") in leg_b_coins
                        and safe_int(o.get("oid")) not in f_oids
                        and not bool(o.get("reduceOnly"))
                    ]
                    if still_resting_b:
                        events.append(
                            {
                                "unit": unit_label,
                                "phase": "ioc_hedge_deferred_unconfirmed_cancel_b",
                                "remaining_resting_b": len(still_resting_b),
                                "unhedged_delta_usd": round(unhedged_delta_usd, 4),
                            }
                        )
                if not still_resting_b and abs(unhedged_delta_usd) > 0.015 * slot_notional:
                    ioc_submitted = False
                    child_cap_usd = float(limits.max_child_usd) if float(limits.max_child_usd) > 0.0 else float("inf")
                    eff_ioc_collar_bps = (
                        min(float(limits.ioc_chase_slippage_bps), float(limits.max_ioc_slippage_bps))
                        if float(limits.max_ioc_slippage_bps) > 0.0
                        else float(limits.ioc_chase_slippage_bps)
                    )

                    def _ioc_oracle_ok(coin_chk: str, mid_chk: float) -> bool:
                        r_chk = float(cur_ref_px.get(coin_chk) or 0.0)
                        if r_chk > 0.0 and mid_chk > 0.0:
                            dev_bps = abs(mid_chk - r_chk) / r_chk * 10_000.0
                            if dev_bps >= 50.0:
                                events.append(
                                    {
                                        "unit": unit_label,
                                        "phase": "ioc_oracle_guard_blocked",
                                        "coin": coin_chk,
                                        "dev_bps": round(dev_bps, 4),
                                        "limit_bps": 50.0,
                                    }
                                )
                                return False
                        return True

                    # Prefer completing liquid leg_b coins whose remaining target reduces abs(unhedged_delta_usd)
                    if abs(unhedged_delta_usd) >= float(limits.min_order_usd):
                        seen_comp_coins: set[str] = set()
                        rem_comp_usd = abs(unhedged_delta_usd)
                        for o_b in leg_b:
                            if rem_comp_usd <= 0.015 * slot_notional or rem_comp_usd < float(limits.min_order_usd):
                                break
                            if o_b.coin in seen_comp_coins or o_b.coin not in meta or o_b.coin not in cur_bbo:
                                continue
                            seen_comp_coins.add(o_b.coin)
                            bid_b, ask_b, _ = cur_bbo[o_b.coin]
                            mid_b = 0.5 * (bid_b + ask_b)
                            if mid_b <= 0.0 or not _ioc_oracle_ok(o_b.coin, mid_b):
                                continue
                            base_b = float(entry_base_pos_b.get(o_b.coin, 0.0) or 0.0)
                            intended_b = base_b + float(expected_signed_sz_b.get(o_b.coin, 0.0) or 0.0)
                            cur_b = float(cur_acct.positions_sz.get(o_b.coin, 0.0) or 0.0)
                            rem_signed_b = intended_b - cur_b
                            # Only complete if filling rem_signed_b moves net imbalance toward zero
                            if rem_signed_b * unhedged_delta_usd >= 0.0:
                                continue
                            coin_rem_usd = min(rem_comp_usd, abs(rem_signed_b) * mid_b)
                            if coin_rem_usd < float(limits.min_order_usd):
                                continue
                            spec_b = meta[o_b.coin]
                            ioc_px = _ioc_cross_price(
                                o_b.side,
                                bid_b,
                                ask_b,
                                spec_b.sz_decimals,
                                collar_bps=eff_ioc_collar_bps,
                                ref_px=float(cur_ref_px.get(o_b.coin) or 0.0),
                                max_oracle_dev_pct=_effective_entry_oracle_dev_cap(o_b.coin, limits),
                            )
                            if ioc_px <= 0.0:
                                continue
                            rem_coin_usd = coin_rem_usd
                            while rem_coin_usd >= float(limits.min_order_usd):
                                slice_usd = min(rem_coin_usd, child_cap_usd)
                                ioc_sz = round_hl_size(slice_usd / mid_b, spec_b.sz_decimals)
                                if ioc_sz <= 0.0 or ioc_sz * mid_b < float(limits.min_order_usd):
                                    break
                                ioc_ord = PlannedOrder(
                                    coin=o_b.coin,
                                    side=o_b.side,
                                    limit_px=ioc_px,
                                    sz=ioc_sz,
                                    notional_usd=round(ioc_sz * ioc_px, 2),
                                    reduce_only=False,
                                    tif="Ioc",
                                )
                                if not _ioc_passes_stp(ioc_ord):
                                    break
                                ioc_resp = adapter.place_ioc_order(ioc_ord)
                                submitted.append(ioc_ord)
                                placed.append(ioc_resp)
                                ioc_submitted = True
                                filled_slice_usd = ioc_sz * mid_b
                                rem_coin_usd -= filled_slice_usd
                                rem_comp_usd = max(0.0, rem_comp_usd - filled_slice_usd)
                                events.append(
                                    {
                                        "unit": unit_label,
                                        "phase": "ioc_hedge_completion_fallback",
                                        "coin": o_b.coin,
                                        "side": o_b.side,
                                        "reduce_only": False,
                                        "slice_notional_usd": round(ioc_sz * ioc_px, 2),
                                        "unhedged_delta_usd": round(unhedged_delta_usd, 4),
                                        "unhedged_pct_of_slot": round((abs(unhedged_delta_usd) / slot_notional) * 100.0, 4),
                                    }
                                )
                    if ioc_submitted:
                        cur_acct = fetch_account_fn()
                        unhedged_delta_usd = _post_trade_imbalance_usd(cur_acct)
                    # Otherwise (or if completion IOC was rejected/partial), submit canonical reduce_only IOC unwind
                    if abs(unhedged_delta_usd) > 0.015 * slot_notional:
                        seen_excess_coins: set[str] = set()
                        rem_unwind_usd = abs(unhedged_delta_usd)
                        for o_ex in list(leg_a) + list(leg_b):
                            if rem_unwind_usd <= 0.015 * slot_notional:
                                break
                            if o_ex.coin in seen_excess_coins or o_ex.coin not in meta or o_ex.coin not in cur_bbo:
                                continue
                            seen_excess_coins.add(o_ex.coin)
                            cur_sz_ex = float(cur_acct.positions_sz.get(o_ex.coin, 0.0) or 0.0)
                            if abs(cur_sz_ex) <= 1e-12:
                                continue
                            if cur_sz_ex * unhedged_delta_usd <= 0.0:
                                continue
                            close_side = "sell" if cur_sz_ex > 0.0 else "buy"
                            bid_ex, ask_ex, _ = cur_bbo[o_ex.coin]
                            mid_ex = 0.5 * (bid_ex + ask_ex)
                            if mid_ex <= 0.0 or not _ioc_oracle_ok(o_ex.coin, mid_ex):
                                continue
                            spec_ex = meta[o_ex.coin]
                            ioc_px = _ioc_cross_price(
                                close_side,
                                bid_ex,
                                ask_ex,
                                spec_ex.sz_decimals,
                                collar_bps=eff_ioc_collar_bps,
                                ref_px=float(cur_ref_px.get(o_ex.coin) or 0.0),
                                max_oracle_dev_pct=float(limits.max_exit_oracle_collar_pct),
                            )
                            if ioc_px <= 0.0:
                                continue
                            rem_close_sz = min(abs(cur_sz_ex), rem_unwind_usd / mid_ex)
                            max_child_sz = (child_cap_usd / mid_ex) if math.isfinite(child_cap_usd) else rem_close_sz
                            while rem_close_sz > 1e-12 and rem_unwind_usd > 0.015 * slot_notional:
                                slice_sz = min(rem_close_sz, max_child_sz)
                                ioc_sz = round_hl_size(slice_sz, spec_ex.sz_decimals)
                                if ioc_sz <= 0.0:
                                    break
                                ioc_ord = PlannedOrder(
                                    coin=o_ex.coin,
                                    side=close_side,
                                    limit_px=ioc_px,
                                    sz=ioc_sz,
                                    notional_usd=round(ioc_sz * ioc_px, 2),
                                    reduce_only=True,
                                    tif="Ioc",
                                )
                                if not _ioc_passes_stp(ioc_ord):
                                    break
                                ioc_resp = adapter.place_ioc_order(ioc_ord)
                                submitted.append(ioc_ord)
                                placed.append(ioc_resp)
                                rem_close_sz -= ioc_sz
                                rem_unwind_usd = max(0.0, rem_unwind_usd - ioc_sz * mid_ex)
                                events.append(
                                    {
                                        "unit": unit_label,
                                        "phase": "ioc_reduce_unhedged_fallback",
                                        "coin": o_ex.coin,
                                        "side": close_side,
                                        "reduce_only": True,
                                        "unhedged_delta_usd": round(unhedged_delta_usd, 4),
                                        "unhedged_pct_of_slot": round((abs(unhedged_delta_usd) / slot_notional) * 100.0, 4),
                                    }
                                )

    return submitted, placed, {"enabled": True, "units": len(units), "events": events}


def compute_risk_config_hash(limits: RiskLimits, *, require_agent_wallet: bool = False) -> str:
    """Canonical SHA-256 prefix of risk limits for audit-trail timelock/tamper visibility."""
    import hashlib as _hashlib

    payload = {**asdict(limits), "require_agent_wallet": bool(require_agent_wallet)}
    return _hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def detect_coin_stop_loss_and_cooldowns(
    account: AccountSnapshot,
    limits: RiskLimits,
    reference_px: dict[str, float] | None = None,
    bbo: dict[str, tuple[float, float, int]] | None = None,
    now_ms: int | None = None,
    stop_loss_cooldowns_path: Path | None = None,
    *,
    foreign_coins: set[str] | None = None,
) -> tuple[list[str], dict[str, int], set[str]]:
    """Read-only evaluation of per-coin unrealized-loss stop-losses and active cooldowns.

    Returns ``(coin_stop_loss_triggered, active_sl_cooldowns, sl_active_coins)`` without
    mutating ``stop_loss_cooldowns_path`` (persisting new triggers remains strictly inside
    ``execute_rebalance_cycle``).
    """
    ts_now = int(now_ms if now_ms is not None else time.time() * 1000)
    foreign = {str(c) for c in (foreign_coins or ()) if c}
    active_sl_cooldowns: dict[str, int] = {}
    if (
        stop_loss_cooldowns_path is not None
        and limits.coin_stop_loss_cooldown_hours > 0.0
        and stop_loss_cooldowns_path.is_file()
    ):
        with hwm_file_lock(stop_loss_cooldowns_path):
            active_sl_cooldowns = _load_coin_sl_cooldowns(stop_loss_cooldowns_path, ts_now)

    coin_stop_loss_triggered: list[str] = []
    equity_f = float(account.equity_usd) if account.equity_usd is not None else 0.0
    if not math.isfinite(equity_f):
        _logger.warning("detect_coin_stop_loss_and_cooldowns: non-finite equity_usd=%r", account.equity_usd)
    elif limits.max_coin_unrealized_loss_pct_equity > 0.0 and equity_f > 0.0:
        loss_limit_usd = (float(limits.max_coin_unrealized_loss_pct_equity) / 100.0) * equity_f
        bbo_map = bbo or {}
        ref_map = reference_px or {}
        for c_pos, szi_pos in account.positions_sz.items():
            szi_f = float(szi_pos or 0.0)
            if not math.isfinite(szi_f) or abs(szi_f) <= 1e-12 or c_pos in foreign:
                continue
            if c_pos in account.position_unrealized_pnl_usd:
                raw_upnl = account.position_unrealized_pnl_usd.get(c_pos)
                upnl = float(raw_upnl) if raw_upnl is not None else 0.0
                if not math.isfinite(upnl):
                    _logger.warning(
                        "detect_coin_stop_loss_and_cooldowns: non-finite unrealizedPnl=%r for %s; falling back to mark/entry",
                        raw_upnl,
                        c_pos,
                    )
                    epx = float(account.position_entry_px.get(c_pos, 0.0) or 0.0)
                    rpx = float(ref_map.get(c_pos, 0.0) or 0.0)
                    if (not math.isfinite(rpx) or rpx <= 0.0) and c_pos in bbo_map:
                        rpx = 0.5 * (bbo_map[c_pos][0] + bbo_map[c_pos][1])
                    if math.isfinite(epx) and math.isfinite(rpx) and epx > 0.0 and rpx > 0.0:
                        upnl = szi_f * (rpx - epx)
                    else:
                        coin_stop_loss_triggered.append(c_pos)
                        continue
            else:
                epx = float(account.position_entry_px.get(c_pos, 0.0) or 0.0)
                rpx = float(ref_map.get(c_pos, 0.0) or 0.0)
                if (not math.isfinite(rpx) or rpx <= 0.0) and c_pos in bbo_map:
                    rpx = 0.5 * (bbo_map[c_pos][0] + bbo_map[c_pos][1])
                upnl = szi_f * (rpx - epx) if (math.isfinite(epx) and math.isfinite(rpx) and epx > 0.0 and rpx > 0.0) else 0.0
            if not math.isfinite(upnl) or upnl <= -loss_limit_usd:
                coin_stop_loss_triggered.append(c_pos)
    coin_stop_loss_triggered.sort()
    sl_active_coins = (set(coin_stop_loss_triggered) | set(active_sl_cooldowns.keys())) - foreign
    return coin_stop_loss_triggered, active_sl_cooldowns, sl_active_coins


def execute_rebalance_cycle(
    account: AccountSnapshot,
    target_weights: dict[str, float],
    meta: dict[str, AssetSpec],
    bbo: dict[str, tuple[float, float, int]],
    adapter: ExchangeAdapter,
    *,
    limits: RiskLimits = RiskLimits(),
    high_water_mark_usd: float | None = None,
    audit_log_path: Path | None = None,
    data_root: Path | None = None,
    now_ms: int | None = None,
    funding_apr_by_coin: dict[str, float] | None = None,
    cancel_unmanaged_orders: bool = False,
    skipped_unquoted_coins: list[str] | None = None,
    book_tops: dict[str, BookTop] | None = None,
    reference_px: dict[str, float] | None = None,
    foreign_order_oids: set[int] | None = None,
    foreign_coins: set[str] | None = None,
    orphan_target_weights: dict[str, float] | None = None,
    oracle_equity_usd: float | None = None,
    capital_base_usd: float | None = None,
    book_depth_usd: dict[str, BookDepthUSD] | None = None,
    sleeve_id: str | None = None,
    subaccount_address: str | None = None,
    blocked_entry_coins: set[str] | None = None,
    sibling_open_orders_by_subaccount: dict[str, list[dict[str, Any]]] | None = None,
    asset_ctxs: dict[str, Any] | None = None,
    stop_loss_cooldowns_path: Path | None = None,
    pair_groups: Sequence[dict[str, float]] | None = None,
    paper_universe: Iterable[str] | None = None,
    fetch_account_fn: Callable[[], AccountSnapshot] | None = None,
    fetch_bbo_fn: Callable[[list[str]], dict[str, tuple[float, float, int]]] | None = None,
    fetch_reference_px_fn: Callable[[], dict[str, float]] | None = None,
    fetch_book_depth_fn: Callable[[list[str]], dict[str, BookDepthUSD]] | None = None,
    two_leg_poll_interval_s: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
    watchdog_reduce_only: bool = False,
    pair_controller: PairExecutionController | None = None,
    pair_controller_state_path: Path | None = None,
) -> dict[str, Any]:
    """Run one complete Testnet rebalance cycle: kill-switch -> cancel stale -> place sliced ALO orders.

    ``high_water_mark_usd`` must be the peak equity persisted across cycles; without it the
    drawdown gate only compares equity with itself and can never fire.

    Shared-address isolation: ``foreign_order_oids`` (e.g. ids logged by the MM in
    ``mm_audit.jsonl``) are never cancelled except on an account-risk kill-switch, and positions on
    ``foreign_coins`` (even if present in ``target_weights``) are left to their owning engine.

    Kill-switch behaviour (``summary["derisk_mode"]``):

    * hard data violations (non-finite snapshot, non-positive equity, stale feed) submit nothing;
    * a ``missing_quote`` feed gap halts BBO rebalancing but still unwinds orphan positions
      (reduce-only, oracle-priced) — ``orphan_unwind_only``;
    * account-risk violations (drawdown, free margin, gross, coin cap) cancel every open order and
      keep submitting reduce-only orders toward de-risked targets (``reduce_only``); a drawdown
      breach flattens every position instead (``flatten``, ``limits.flatten_on_drawdown``);
    * a ``capital_floor`` breach (cumulative loss vs ``capital_base_usd``) also flattens and, unlike
      the HWM drawdown gate, stays latched across HWM re-anchors until equity recovers above it.
    """
    cycle_mode = "dry_run" if isinstance(adapter, DryRunAdapter) else "testnet_live"
    ts_now = int(now_ms if now_ms is not None else time.time() * 1000)
    eff_data_root = data_root or (audit_log_path.parent if audit_log_path is not None else None)
    eff_sl_cd_path = (
        stop_loss_cooldowns_path
        if stop_loss_cooldowns_path is not None
        else ((eff_data_root / "hl_testnet_coin_sl_cooldowns.json") if (cycle_mode == "testnet_live" and eff_data_root is not None) else None)
    )
    eff_dd_eq = (
        min(account.equity_usd, float(oracle_equity_usd))
        if oracle_equity_usd is not None and math.isfinite(oracle_equity_usd)
        else account.equity_usd
    )
    hwm = max(float(high_water_mark_usd or 0.0), max(eff_dd_eq, 0.0))
    foreign_oids = {int(o) for o in (foreign_order_oids or set())}
    foreign_order_coins = {
        str(o.get("coin") or "")
        for o in account.open_orders
        if o.get("oid") is not None and safe_int(o.get("oid")) in foreign_oids
    }
    foreign = {c for c in (set(foreign_coins or ()) | foreign_order_coins) if c}

    coin_stop_loss_triggered, active_sl_cooldowns, _ = detect_coin_stop_loss_and_cooldowns(
        account,
        limits,
        reference_px=reference_px,
        bbo=bbo,
        now_ms=ts_now,
        stop_loss_cooldowns_path=eff_sl_cd_path,
        foreign_coins=foreign,
    )
    eff_target_weights, universe_mismatch_coins = enforce_paper_live_universe_parity(
        dict(target_weights),
        paper_universe,
        pair_groups=pair_groups,
        foreign_coins=foreign,
    )
    paper_universe_list = (
        sorted({str(c).strip() for c in paper_universe if str(c).strip()}) if paper_universe is not None else []
    )
    live_nonzero_upper = {str(c).strip().upper() for c, w in eff_target_weights.items() if abs(float(w or 0.0)) > 1e-9}
    paper_dropped_coins = sorted(c for c in paper_universe_list if c.upper() not in live_nonzero_upper)
    for c_sl in coin_stop_loss_triggered:
        eff_target_weights[c_sl] = 0.0

    if limits.coin_stop_loss_cooldown_hours > 0.0:
        cd_until = ts_now + int(float(limits.coin_stop_loss_cooldown_hours) * 3_600_000)
        for c_sl in coin_stop_loss_triggered:
            active_sl_cooldowns[c_sl] = cd_until
        if eff_sl_cd_path is not None and (coin_stop_loss_triggered or eff_sl_cd_path.is_file()):
            with hwm_file_lock(eff_sl_cd_path):
                _save_coin_sl_cooldowns(eff_sl_cd_path, active_sl_cooldowns)

    for c_cd in active_sl_cooldowns:
        if c_cd not in foreign and c_cd in eff_target_weights:
            eff_target_weights[c_cd] = 0.0
    sl_active_coins = (set(coin_stop_loss_triggered) | set(active_sl_cooldowns.keys())) - foreign
    universe_mismatch_set = set(universe_mismatch_coins)
    sl_pair_adjustments: dict[str, float] = {}
    if pair_groups and sl_active_coins:
        for pair_w in pair_groups:
            if not isinstance(pair_w, dict) or not any(c in sl_active_coins for c in pair_w):
                continue
            # Skip pairs already subtracted by enforce_paper_live_universe_parity to avoid double-subtraction.
            if any(c in universe_mismatch_set for c in pair_w):
                continue
            if not any(abs(float(target_weights.get(c, 0.0) or 0.0)) > 1e-9 for c in pair_w):
                continue
            for c_p, w_p in pair_w.items():
                if not isinstance(c_p, str) or c_p in foreign or c_p in sl_active_coins:
                    continue
                w_pf = float(w_p or 0.0)
                if not math.isfinite(w_pf) or abs(w_pf) <= 1e-12:
                    continue
                sl_pair_adjustments[c_p] = sl_pair_adjustments.get(c_p, 0.0) + w_pf
                if c_p not in eff_target_weights:
                    continue
                cur_w = float(eff_target_weights.get(c_p, 0.0) or 0.0)
                new_w = cur_w - w_pf
                if abs(new_w) <= 1e-6:
                    new_w = 0.0
                eff_target_weights[c_p] = new_w
    coin_sl_cooldown_coins = sorted(active_sl_cooldowns.keys())
    skipped_unquoted = sorted(set(skipped_unquoted_coins or []))
    # Open positions on coins we cannot quote (whether dropped from targets or already target=0)
    # are unmanaged: neither rebalanced nor closable by the ALO planner. Surface all of them.
    unquoted_open_coins = set(skipped_unquoted) | {c for c in account.positions_sz if c not in bbo}
    orphan_positions = {
        c: account.positions_sz[c]
        for c in sorted(unquoted_open_coins)
        if abs(float(account.positions_sz.get(c, 0.0) or 0.0)) > 1e-12
    }
    violations = check_kill_switch(
        account,
        eff_target_weights,
        bbo,
        limits,
        high_water_mark_usd=hwm,
        now_ms=now_ms,
        retained_coins=foreign,
        oracle_equity_usd=oracle_equity_usd,
        capital_base_usd=capital_base_usd,
    )
    # Persist the account view the kill-switch evaluated, so the audit trail (and /metrics) show
    # equity, drawdown and orphan exposure even on cycles where nothing trips.
    orphan_notional_usd = sum(abs(float(account.position_notional_usd.get(c, 0.0) or 0.0)) for c in orphan_positions)
    collateral_diag = diagnose_spot_to_perp_collateral(account)
    account_fields: dict[str, Any] = {
        "equity_usd": round(account.equity_usd, 6),
        "perps_equity_usd": collateral_diag["perps_equity_usd"],
        "spot_usdc_usd": collateral_diag["spot_usdc_usd"],
        "available_spot_usdc_usd": collateral_diag["available_spot_usdc_usd"],
        "spot_to_perp_transfer_needed": collateral_diag["spot_to_perp_transfer_needed"],
        "free_margin_usd": round(account.free_margin_usd, 6),
        "drawdown_pct": round(drawdown_pct(eff_dd_eq, hwm), 4),
        "orphan_notional_usd": round(orphan_notional_usd, 4),
        "positions_sz": {
            str(c): round(float(sz), 8)
            for c, sz in sorted(account.positions_sz.items())
            if abs(float(sz or 0.0)) > 1e-12
        },
        "target_weights": {
            str(c): round(float(w), 6)
            for c, w in sorted(eff_target_weights.items())
            if abs(float(w or 0.0)) > 1e-9
        },
    }
    cap_loss = capital_loss_pct(eff_dd_eq, capital_base_usd)
    if cap_loss is not None:
        account_fields["capital_base_usd"] = round(float(capital_base_usd or 0.0), 6)
        account_fields["capital_loss_pct"] = round(cap_loss, 4)

    _, account_risk, drawdown_breach = classify_violations(violations)
    drawdown_breach = drawdown_breach or any(v.startswith(FLATTEN_VIOLATIONS) for v in violations)
    hard_data = any(v.startswith(HARD_DATA_VIOLATIONS) for v in violations)
    # Reduce-only de-risking is allowed unless the account snapshot itself is untrustworthy; a
    # missing-quote feed gap only removes the affected coins from the BBO planner.
    derisk_allowed = bool(violations) and limits.derisk_on_kill_switch and not hard_data
    flatten = derisk_allowed and account_risk and drawdown_breach and limits.flatten_on_drawdown

    # Account-risk emergency (or explicit opt-in) cancels ALL open orders on the address. Otherwise
    # (normal cycle or a data-integrity halt) only orders in the rebalance scope are cancelled and
    # orders positively identified as another engine's (MM) are preserved.
    if (violations and account_risk) or cancel_unmanaged_orders:
        orders_to_cancel = list(account.open_orders)
    else:
        managed_coins = (set(eff_target_weights.keys()) | set(account.positions_sz.keys()) | set(skipped_unquoted)) - foreign
        orders_to_cancel = [
            o
            for o in account.open_orders
            if str(o.get("coin") or "") in managed_coins and safe_int(o.get("oid")) not in foreign_oids
        ]
    cancelled: list[dict[str, Any]] = []
    if orders_to_cancel:
        try:
            cancelled = adapter.cancel_all_open_orders(orders_to_cancel) or []
        except Exception as exc:
            cancelled = [{"mode": cycle_mode, "error": f"{type(exc).__name__}: {exc}", "requests": orders_to_cancel}]
    # Never stack new exposure on a coin whose old orders may still rest, and never open exposure
    # into a book that is dislocated from the oracle or too thin/wide; reduce-only orders remain allowed.
    cancel_failed = cancel_failed_coins(cancelled, orders_to_cancel) if orders_to_cancel else set()
    oracle_blocked = oracle_band_blocked_coins(bbo, reference_px, limits)
    perp_eq_for_collar = effective_perp_equity_usd(account)
    free_pct_for_collar = (account.free_margin_usd / perp_eq_for_collar * 100.0) if perp_eq_for_collar > 0 else 0.0
    healthy_margin_for_collar = free_pct_for_collar >= limits.min_free_margin_pct
    est_entry_notional_by_coin: dict[str, float] = {}
    if perp_eq_for_collar > 0:
        for c_t, w_t in eff_target_weights.items():
            if c_t not in bbo:
                continue
            mid_t = 0.5 * (bbo[c_t][0] + bbo[c_t][1])
            cur_ntl_t = float(account.positions_sz.get(c_t, 0.0) or 0.0) * mid_t
            tgt_ntl_t = perp_eq_for_collar * float(w_t)
            if cur_ntl_t * tgt_ntl_t < 0:
                est_entry_notional_by_coin[c_t] = abs(tgt_ntl_t)
            elif abs(tgt_ntl_t) > abs(cur_ntl_t):
                est_entry_notional_by_coin[c_t] = abs(tgt_ntl_t) - abs(cur_ntl_t)
    l2_liquidity_rejections = evaluate_testnet_l2_liquidity_filters(
        bbo,
        limits,
        book_depth_usd=book_depth_usd,
        order_notional_by_coin=est_entry_notional_by_coin,
    )
    thin_blocked = set(l2_liquidity_rejections.keys())
    allowlist_blocked = allowlist_blocked_coins(
        set(eff_target_weights) | set(bbo) | {str(c) for c in (blocked_entry_coins or set()) if c},
        limits,
    )
    toxic_blocked = toxic_asset_blocked_coins(
        set(eff_target_weights) | set(bbo),
        asset_ctxs,
        limits,
        funding_apr_by_coin=funding_apr_by_coin,
    )
    extra_entry_blocked = {str(c) for c in (blocked_entry_coins or set()) if c} | sl_active_coins
    extra_upper = {c.upper() for c in extra_entry_blocked} | {
        str(c).strip().upper() for c in limits.blocked_coins if str(c).strip()
    }
    extra_entry_blocked |= {c for c in eff_target_weights if c.upper() in extra_upper}
    extra_entry_blocked |= {c for c in account.positions_sz if c.upper() in extra_upper}
    if pair_groups:
        pre_leg_blocked = oracle_blocked | thin_blocked | toxic_blocked | allowlist_blocked
        healthy_pair_coins: set[str] = set()
        blocked_pair_coins: set[str] = set()
        for pw in pair_groups:
            if not isinstance(pw, dict):
                continue
            pw_coins = [c for c in pw if c not in foreign]
            if any(c in (pre_leg_blocked | extra_entry_blocked) for c in pw_coins):
                if any(c in pre_leg_blocked for c in pw_coins):
                    blocked_pair_coins.update(pw_coins)
            else:
                healthy_pair_coins.update(pw_coins)
        for c in blocked_pair_coins - healthy_pair_coins:
            extra_entry_blocked.add(c)
    entry_blocked = cancel_failed | oracle_blocked | thin_blocked | toxic_blocked | allowlist_blocked | extra_entry_blocked

    rejection_reasons: dict[str, list[str]] = {c: list(rs) for c, rs in sorted(l2_liquidity_rejections.items())}
    for c_al in sorted(allowlist_blocked):
        rejection_reasons.setdefault(c_al, []).append("testnet_universe_not_allowlisted")

    # Track uncancelled open orders by (coin, side) so cancel failures never stack duplicate reduce-only closes.
    uncancelled_by_coin_side: dict[tuple[str, str], list[dict[str, Any]]] = {}
    if cancel_failed:
        for oo in orders_to_cancel:
            if not isinstance(oo, dict):
                continue
            c_oo = str(oo.get("coin") or "").strip()
            if c_oo not in cancel_failed:
                continue
            s_raw = str(oo.get("side") or "").strip().upper()
            s_norm = "buy" if s_raw in {"B", "BUY"} else ("sell" if s_raw in {"A", "S", "SELL"} else "")
            if s_norm:
                uncancelled_by_coin_side.setdefault((c_oo, s_norm), []).append(oo)

    def _allow_order_with_cancel_failed(order: PlannedOrder) -> bool:
        if order.coin not in cancel_failed:
            return True
        if not order.reduce_only:
            return False
        same_side_oo = uncancelled_by_coin_side.get((order.coin, order.side))
        if not same_side_oo:
            return True
        if not flatten:
            return False
        if not all(bool(o_rest.get("reduceOnly")) for o_rest in same_side_oo):
            return False
        rest_sz = 0.0
        for o_rest in same_side_oo:
            try:
                rest_sz += abs(float(o_rest.get("sz", o_rest.get("origSz", 0.0)) or 0.0))
            except (TypeError, ValueError):
                return False
        cur_abs = abs(float(account.positions_sz.get(order.coin, 0.0) or 0.0))
        return rest_sz + 1e-9 < cur_abs

    orphan_unwinds: list[PlannedOrder] = []
    if limits.unwind_unquoted_orphans and not hard_data:
        if flatten:
            eff_orphan_targets: dict[str, float] = {}
        else:
            raw_orphan_targets = (
                orphan_target_weights if orphan_target_weights is not None else eff_target_weights
            )
            blocked_upper_orph = {str(c).strip().upper() for c in limits.blocked_coins if str(c).strip()}
            sl_upper_orph = {str(c).strip().upper() for c in sl_active_coins if str(c).strip()}
            eff_orphan_targets = {
                c: (
                    0.0
                    if (c in sl_active_coins or str(c).strip().upper() in (blocked_upper_orph | sl_upper_orph))
                    else w
                )
                for c, w in raw_orphan_targets.items()
            }
            if orphan_target_weights is not None and sl_pair_adjustments:
                for c_adj, w_adj in sl_pair_adjustments.items():
                    if c_adj in foreign or c_adj in sl_active_coins or str(c_adj).strip().upper() in (blocked_upper_orph | sl_upper_orph):
                        continue
                    if c_adj not in eff_orphan_targets:
                        continue
                    cur_ow = float(eff_orphan_targets.get(c_adj, 0.0) or 0.0)
                    new_ow = cur_ow - w_adj
                    if abs(new_ow) <= 1e-6:
                        new_ow = 0.0
                    eff_orphan_targets[c_adj] = new_ow
        orphan_unwinds = plan_orphan_unwind_orders(
            account,
            meta,
            bbo,
            book_tops,
            reference_px,
            limits=limits,
            exclude_coins=set() if flatten else foreign,
            # Keep strategy-intended holdings on unquoted coins, except when flattening or stopped-out/blocked.
            target_weights=eff_orphan_targets,
        )

    if violations:
        derisk_mode = "none"
        derisk_orders: list[PlannedOrder] = []
        if not derisk_allowed:
            orphan_unwinds = []
        elif not account_risk and orphan_unwinds:
            # Feed gap (missing quotes) halts BBO rebalancing, but oracle-priced reduce-only
            # unwinds of orphans only shrink exposure and remain allowed.
            derisk_mode = "orphan_unwind_only"
            derisk_orders = list(orphan_unwinds)
        if derisk_allowed and account_risk:
            derisk_mode = "flatten" if flatten else "reduce_only"
            if flatten:
                plan_targets = {c: 0.0 for c in eff_target_weights}
            else:
                # 1) Clamp sign reversals to 0 so the closing leg executes without opening the new side.
                plan_targets = {
                    c: (0.0 if float(account.positions_sz.get(c, 0.0) or 0.0) * float(w) < 0 else float(w))
                    for c, w in eff_target_weights.items()
                }
                # 2) Enforce single-coin / altcoin cap so a coin_cap violation trims down to coin_weight_cap.
                plan_targets = {
                    c: (
                        math.copysign(min(abs(w), limits.coin_weight_cap(c)), w)
                        if limits.coin_weight_cap(c) > 0
                        else w
                    )
                    for c, w in plan_targets.items()
                }
                # 3) On gross_leverage breach, scale quoted targets so total gross <= 0.95 * max_gross_leverage.
                perp_eq_derisk = effective_perp_equity_usd(account)
                if any(v.startswith("gross_leverage") for v in violations) and perp_eq_derisk > 0:
                    fixed_gross_w = sum(
                        abs(float(account.position_notional_usd.get(c, 0.0) or 0.0)) / perp_eq_derisk
                        for c, sz in account.positions_sz.items()
                        if abs(float(sz or 0.0)) > 1e-12 and (c not in bbo or c in foreign)
                    )
                    avail_gross = max(0.0, limits.max_gross_leverage * 0.95 - fixed_gross_w)
                    quoted_gross = sum(
                        abs(w) for c, w in plan_targets.items() if c in bbo and c not in foreign
                    )
                    if quoted_gross > avail_gross and quoted_gross > 1e-9:
                        g_scale = avail_gross / quoted_gross
                        plan_targets = {c: w * g_scale for c, w in plan_targets.items()}
                # 4) On low_free_margin breach, scale targets down so held==target positions still shed margin.
                if any(v.startswith("low_free_margin") for v in violations) and perp_eq_derisk > 0:
                    free_pct = (account.free_margin_usd / perp_eq_derisk) * 100.0
                    m_scale = (
                        0.0
                        if free_pct <= 0.0
                        else min(0.5, max(0.0, 1.0 - (limits.min_free_margin_pct - free_pct) / 50.0))
                    )
                    plan_targets = {c: w * m_scale for c, w in plan_targets.items()}
            derisk_orders = [
                o
                for o in plan_rebalance_orders(
                    account,
                    plan_targets,
                    meta,
                    bbo,
                    limits,
                    funding_apr_by_coin=funding_apr_by_coin,
                    now_ms=now_ms,
                    exclude_coins=set() if flatten else foreign,
                    reference_px=reference_px,
                    apply_exit_collar=healthy_margin_for_collar,
                )
                if o.reduce_only
            ] + orphan_unwinds
        derisk_orders = [
            o
            for o in derisk_orders
            if (o.reduce_only or o.coin not in entry_blocked) and _allow_order_with_cancel_failed(o)
        ]
        derisk_stp_conflicts: list[dict[str, Any]] = []
        if sibling_open_orders_by_subaccount and derisk_orders:
            from hl_quant.hl_portfolio_netting import check_subaccount_stp_conflicts

            derisk_orders, derisk_stp_conflicts = check_subaccount_stp_conflicts(
                derisk_orders,
                sibling_open_orders_by_subaccount,
                own_subaccount=subaccount_address or sleeve_id,
            )
        placed = _submit_alo_orders(adapter, derisk_orders, meta=meta)
        ok_count = sum(1 for r in placed if _order_record_succeeded(r))
        rejected_count = len(placed) - ok_count
        summary = {
            "mode": cycle_mode,
            "status": "kill_switch_triggered",
            "violations": violations,
            "derisk_mode": derisk_mode,
            "stp_conflicts": derisk_stp_conflicts,
            "cancelled_count": cancelled_orders_count(cancelled),
            "placed_count": ok_count,
            "rejected_count": rejected_count,
            "total_notional_usd": _accepted_notional_usd(derisk_orders, placed),
            "orphan_unwind_count": len(orphan_unwinds),
            "cancel_failed_coins": sorted(cancel_failed),
            "oracle_band_blocked_coins": sorted(oracle_blocked),
            "thin_book_blocked_coins": sorted(thin_blocked),
            "universe_mismatch_coins": universe_mismatch_coins,
            "universe_parity_ok": len(universe_mismatch_coins) == 0,
            "paper_universe_count": len(paper_universe_list),
            "paper_dropped_coins": paper_dropped_coins,
            "l2_liquidity_rejections": l2_liquidity_rejections,
            "allowlist_blocked_coins": sorted(allowlist_blocked),
            "rejection_reasons": rejection_reasons,
            "toxic_asset_blocked_coins": sorted(toxic_blocked),
            "coin_stop_loss_triggered": coin_stop_loss_triggered,
            "coin_stop_loss_cooldown_coins": coin_sl_cooldown_coins,
            "high_water_mark_usd": hwm,
            "skipped_unquoted_coins": skipped_unquoted,
            "orphan_positions": orphan_positions,
            "foreign_coins": sorted(foreign),
            **account_fields,
            "orders": placed,
        }
    else:
        eff_cal_root = data_root if data_root is not None else (audit_log_path.parent if audit_log_path is not None else None)
        mm_cal_map = load_mm_calibration_kappa(eff_cal_root) if limits.use_kappa_alo_offset else None
        planned = plan_rebalance_orders(
            account,
            eff_target_weights,
            meta,
            bbo,
            limits,
            funding_apr_by_coin=funding_apr_by_coin,
            now_ms=now_ms,
            exclude_coins=foreign,
            reference_px=reference_px,
            apply_exit_collar=healthy_margin_for_collar,
            mm_calibration=mm_cal_map,
        )
        leverage_updates: list[dict[str, Any]] = []
        blocked_isolated_coins: set[str] = set()
        blocked_leverage_coins: set[str] = set()
        planned_non_reduce_coins = {
            o.coin for o in planned if not o.reduce_only and o.coin in meta
        }
        held_mismatched_coins: set[str] = set()
        for coin, cur_sz in account.positions_sz.items():
            if abs(float(cur_sz or 0.0)) <= 1e-12 or coin in foreign or coin not in meta:
                continue
            spec = meta[coin]
            if spec.only_isolated and not limits.allow_only_isolated:
                continue
            cur_mode, cur_lev = account.position_leverage.get(coin, ("", 0))
            if not cur_mode:
                continue
            is_cross = not spec.only_isolated
            expected_mode = "cross" if is_cross else "isolated"
            target_lev = max(
                1,
                min(spec.max_leverage, limits.default_cross_leverage if is_cross else limits.default_isolated_leverage),
            )
            if cur_mode != expected_mode or cur_lev != target_lev:
                held_mismatched_coins.add(coin)

        # Preserve planned order sequence first, then normalize any held managed positions with stale leverage.
        lev_candidates: list[str] = []
        seen_lev_coins: set[str] = set()
        for o in planned:
            if not o.reduce_only and o.coin in meta and o.coin not in seen_lev_coins:
                seen_lev_coins.add(o.coin)
                lev_candidates.append(o.coin)
        for coin in sorted(held_mismatched_coins):
            if coin not in seen_lev_coins:
                seen_lev_coins.add(coin)
                lev_candidates.append(coin)

        for coin in lev_candidates:
            spec = meta[coin]
            is_cross = not spec.only_isolated
            target_lev = max(1, min(spec.max_leverage, limits.default_cross_leverage if is_cross else limits.default_isolated_leverage))
            cur_mode, cur_lev = account.position_leverage.get(coin, ("", 0))
            expected_mode = "cross" if is_cross else "isolated"
            if cur_mode == expected_mode and cur_lev == target_lev:
                continue
            try:
                upd = adapter.set_leverage(coin, target_lev, is_cross=is_cross)
            except Exception as exc:
                upd = {"coin": coin, "leverage": target_lev, "is_cross": is_cross, "error": str(exc)}
            leverage_updates.append(upd)
            if not leverage_update_ok(upd) and coin in planned_non_reduce_coins:
                # Never open exposure at an unknown (exchange default / max) leverage.
                (blocked_isolated_coins if spec.only_isolated else blocked_leverage_coins).add(coin)

        blocked = blocked_isolated_coins | blocked_leverage_coins | entry_blocked
        surviving = [
            o for o in planned if (o.reduce_only or o.coin not in blocked) and _allow_order_with_cancel_failed(o)
        ]

        # Apply Global Circuit Breaker and Sub-Account STP gates BEFORE the portfolio-rotation delta
        # guard so stripping a replacement entry leg cannot let its paired reduce_only rotation leg
        # strand an existing hedge naked (while standalone net-exposure-reducing unwinds still pass!).
        cb_violations: list[str] = []
        cb_dropped_coins: set[str] = set()
        if eff_data_root is not None:
            from hl_quant.hl_circuit_breaker import is_entries_halted

            cb_halted, cb_reason = is_entries_halted(eff_data_root, now_ms=now_ms)
            if cb_halted:
                cb_dropped_coins = {o.coin for o in surviving if not o.reduce_only}
                surviving = [o for o in surviving if o.reduce_only]
                cb_violations.append(f"global_circuit_breaker:{cb_reason}")

        # Apply watchdog reduce-only entry filtering BEFORE the EXEC-10 rotation delta guard so
        # stripping a replacement entry leg during a stop-loss/orphan watchdog cycle defers its
        # paired reduce-only rotation close instead of stranding an unrelated hedge naked.
        watchdog_dropped_coins: set[str] = set()
        if watchdog_reduce_only:
            watchdog_dropped_coins = {o.coin for o in surviving if not o.reduce_only}
            surviving = [o for o in surviving if o.reduce_only]

        stp_conflicts: list[dict[str, Any]] = []
        stp_dropped_coins: set[str] = set()
        if sibling_open_orders_by_subaccount and (surviving or orphan_unwinds):
            from hl_quant.hl_portfolio_netting import check_subaccount_stp_conflicts

            if surviving:
                pre_stp_coins = {o.coin for o in surviving if not o.reduce_only}
                surviving, stp_c_main = check_subaccount_stp_conflicts(
                    surviving,
                    sibling_open_orders_by_subaccount,
                    own_subaccount=subaccount_address or sleeve_id,
                )
                stp_conflicts.extend(stp_c_main)
                stp_dropped_coins = pre_stp_coins - {o.coin for o in surviving if not o.reduce_only}
            if orphan_unwinds:
                orphan_unwinds, stp_c_orph = check_subaccount_stp_conflicts(
                    orphan_unwinds,
                    sibling_open_orders_by_subaccount,
                    own_subaccount=subaccount_address or sleeve_id,
                )
                stp_conflicts.extend(stp_c_orph)

        # EXEC-10: When oracle_blocked / thin_blocked / leverage / funding-trap / CB / STP drops non-reduce-only
        # entry orders on one side of a two-sided rebalance, scale down opposing non-reduce-only entry legs
        # proportionally so we never open large unhedged directional beta.
        unblocked_baseline = plan_rebalance_orders(
            account,
            eff_target_weights,
            meta,
            bbo,
            limits,
            funding_apr_by_coin=None,
            now_ms=0,
            exclude_coins=foreign,
            reference_px=reference_px,
            apply_exit_collar=healthy_margin_for_collar,
        )
        asymmetry_dropped_coins = (
            blocked_isolated_coins
            | blocked_leverage_coins
            | cancel_failed
            | oracle_blocked
            | thin_blocked
            | toxic_blocked
            | allowlist_blocked
            | extra_entry_blocked
            | cb_dropped_coins
            | watchdog_dropped_coins
            | stp_dropped_coins
            | ({o.coin for o in unblocked_baseline if not o.reduce_only} - {o.coin for o in planned if not o.reduce_only})
        )
        if asymmetry_dropped_coins:
            def _order_mid_ntl(order: PlannedOrder) -> float:
                mid_p = 0.5 * (bbo[order.coin][0] + bbo[order.coin][1]) if order.coin in bbo else order.limit_px
                return order.sz * mid_p

            def _signed_order_ntl(order: PlannedOrder) -> float:
                return _order_mid_ntl(order) if order.side == "buy" else -_order_mid_ntl(order)

            perp_eq_cycle = max(0.0, effective_perp_equity_usd(account))
            managed_scope = (
                (set(account.positions_sz) | {o.coin for o in unblocked_baseline} | {o.coin for o in surviving})
                - foreign
            )
            cur_net_usd = 0.0
            for c_pos in managed_scope:
                c_sz = float(account.positions_sz.get(c_pos, 0.0) or 0.0)
                if abs(c_sz) <= 1e-12:
                    continue
                if c_pos in bbo:
                    cur_net_usd += c_sz * 0.5 * (bbo[c_pos][0] + bbo[c_pos][1])
                elif c_pos in account.position_notional_usd and abs(float(account.position_notional_usd[c_pos] or 0.0)) > 0:
                    cur_net_usd += math.copysign(abs(float(account.position_notional_usd[c_pos])), c_sz)
                elif reference_px and c_pos in reference_px and float(reference_px[c_pos] or 0.0) > 0:
                    cur_net_usd += c_sz * float(reference_px[c_pos])

            intended_net_usd = cur_net_usd + sum(_signed_order_ntl(o) for o in unblocked_baseline)
            raw_post_net_usd = cur_net_usd + sum(_signed_order_ntl(o) for o in surviving)
            net_tol = max(
                abs(intended_net_usd) + float(limits.min_order_usd),
                (max(0.0, float(limits.max_post_trade_net_delta_pct)) / 100.0) * perp_eq_cycle,
            )

            intended_buy_ntl = sum(_order_mid_ntl(o) for o in unblocked_baseline if not o.reduce_only and o.side == "buy")
            intended_sell_ntl = sum(_order_mid_ntl(o) for o in unblocked_baseline if not o.reduce_only and o.side == "sell")
            if abs(raw_post_net_usd) > net_tol and intended_buy_ntl > 0.0 and intended_sell_ntl > 0.0:
                surv_buy_ntl = sum(_order_mid_ntl(o) for o in surviving if not o.reduce_only and o.side == "buy")
                surv_sell_ntl = sum(_order_mid_ntl(o) for o in surviving if not o.reduce_only and o.side == "sell")
                r_buy = surv_buy_ntl / intended_buy_ntl
                r_sell = surv_sell_ntl / intended_sell_ntl
                scale_side: str | None = None
                side_scale = 1.0
                if r_buy + 1e-6 < r_sell and r_sell > 0:
                    scale_side = "sell"
                    side_scale = max(0.0, r_buy / r_sell)
                elif r_sell + 1e-6 < r_buy and r_buy > 0:
                    scale_side = "buy"
                    side_scale = max(0.0, r_sell / r_buy)
                if scale_side is not None and side_scale < 1.0 - 1e-6:
                    coin_totals: dict[str, tuple[float, float]] = {}
                    coin_order: list[str] = []
                    for o in surviving:
                        if o.reduce_only or o.side != scale_side:
                            continue
                        if o.coin not in coin_totals:
                            coin_order.append(o.coin)
                            coin_totals[o.coin] = (o.sz, o.limit_px)
                        else:
                            prev_sz, lpx = coin_totals[o.coin]
                            coin_totals[o.coin] = (prev_sz + o.sz, lpx)
                    resliced_by_coin: dict[str, list[PlannedOrder]] = {}
                    if side_scale > 1e-9:
                        for c_name in coin_order:
                            if c_name not in meta:
                                continue
                            tot_sz, lpx = coin_totals[c_name]
                            mid_px = 0.5 * (bbo[c_name][0] + bbo[c_name][1]) if c_name in bbo else lpx
                            resliced_by_coin[c_name] = _emit_sliced_alo_leg(
                                c_name,
                                scale_side,
                                tot_sz * side_scale,
                                lpx,
                                meta[c_name].sz_decimals,
                                reduce_only=False,
                                is_full_close=False,
                                max_child_usd=limits.max_child_usd,
                                min_order_usd=limits.min_order_usd,
                                start_child_index=0,
                                ref_px=mid_px,
                            )
                    emitted_scaled_coins: set[str] = set()
                    rebalanced_surviving: list[PlannedOrder] = []
                    for o in surviving:
                        if o.reduce_only or o.side != scale_side:
                            rebalanced_surviving.append(o)
                            continue
                        if o.coin not in emitted_scaled_coins:
                            emitted_scaled_coins.add(o.coin)
                            rebalanced_surviving.extend(resliced_by_coin.get(o.coin, []))
                    surviving = rebalanced_surviving

            # Portfolio-rotation delta guard: when a replacement leg is blocked (e.g. rotating
            # Long SOL -> Long BTC while Short ETH stays open, and BTC is blocked), executing the
            # reduce_only SOL close would strand Short ETH 100% unhedged. Trim/defer non-mandatory
            # opposing orders in normal rebalancing so |post_net_usd| stays within tolerance.
            post_net_usd = cur_net_usd + sum(_signed_order_ntl(o) for o in surviving)
            if abs(post_net_usd) > net_tol:
                excess_net = post_net_usd - intended_net_usd
                trim_side = "buy" if excess_net > 0 else ("sell" if excess_net < 0 else None)
                if trim_side is not None and (post_net_usd * excess_net > 0):
                    def _is_trimmable(order: PlannedOrder) -> bool:
                        if order.side != trim_side or order.coin not in meta:
                            return False
                        if order.reduce_only and order.coin in sl_active_coins:
                            return False
                        if meta[order.coin].only_isolated and not limits.allow_only_isolated:
                            return False
                        return True

                    trim_ntl = sum(_order_mid_ntl(o) for o in surviving if _is_trimmable(o))
                    if trim_ntl > 0.0:
                        need_cut = min(trim_ntl, abs(excess_net))
                        keep_scale = max(0.0, 1.0 - need_cut / trim_ntl)
                        if keep_scale < 1.0 - 1e-6:
                            grp_totals: dict[tuple[str, bool], tuple[float, float]] = {}
                            grp_order: list[tuple[str, bool]] = []
                            for o in surviving:
                                if not _is_trimmable(o):
                                    continue
                                gk = (o.coin, bool(o.reduce_only))
                                if gk not in grp_totals:
                                    grp_order.append(gk)
                                    grp_totals[gk] = (o.sz, o.limit_px)
                                else:
                                    p_sz, lpx = grp_totals[gk]
                                    grp_totals[gk] = (p_sz + o.sz, lpx)
                            resliced_grp: dict[tuple[str, bool], list[PlannedOrder]] = {}
                            if keep_scale > 1e-9:
                                for c_name, is_ro in grp_order:
                                    tot_sz, lpx = grp_totals[(c_name, is_ro)]
                                    mid_px = 0.5 * (bbo[c_name][0] + bbo[c_name][1]) if c_name in bbo else lpx
                                    resliced_grp[(c_name, is_ro)] = _emit_sliced_alo_leg(
                                        c_name,
                                        trim_side,
                                        tot_sz * keep_scale,
                                        lpx,
                                        meta[c_name].sz_decimals,
                                        reduce_only=is_ro,
                                        is_full_close=False,
                                        max_child_usd=limits.max_child_usd,
                                        min_order_usd=limits.min_order_usd,
                                        start_child_index=0,
                                        ref_px=mid_px,
                                    )
                            emitted_grp: set[tuple[str, bool]] = set()
                            trimmed_surviving: list[PlannedOrder] = []
                            for o in surviving:
                                if not _is_trimmable(o):
                                    trimmed_surviving.append(o)
                                    continue
                                gk = (o.coin, bool(o.reduce_only))
                                if gk not in emitted_grp:
                                    emitted_grp.add(gk)
                                    trimmed_surviving.extend(resliced_grp.get(gk, []))
                            surviving = trimmed_surviving

                    # Stranded held-leg delta unwind: when entry-blocking a hedge leg (e.g. BTC thin/oracle-blocked)
                    # leaves an ALREADY-held opposing leg (e.g. Short ETH) naked beyond net_tol with no surviving
                    # orders left to trim, emit passive reduce-only ALO unwind slices on the stranded held leg(s).
                    post_net_after_trim = cur_net_usd + sum(_signed_order_ntl(o) for o in surviving)
                    rem_excess_net = post_net_after_trim - intended_net_usd
                    if abs(post_net_after_trim) > net_tol and (post_net_after_trim * rem_excess_net > 0):
                        unwind_side = "sell" if rem_excess_net > 0 else "buy"
                        surv_coins = {o.coin for o in surviving}
                        elig_held: list[tuple[str, float, float]] = []
                        for c_h in sorted(managed_scope):
                            if c_h in foreign or c_h in surv_coins or c_h not in bbo or c_h not in meta:
                                continue
                            cur_sz_h = float(account.positions_sz.get(c_h, 0.0) or 0.0)
                            if (rem_excess_net > 0 and cur_sz_h <= 1e-12) or (rem_excess_net < 0 and cur_sz_h >= -1e-12):
                                continue
                            mid_h = 0.5 * (bbo[c_h][0] + bbo[c_h][1])
                            if mid_h > 0:
                                elig_held.append((c_h, abs(cur_sz_h), abs(cur_sz_h) * mid_h))
                        tot_elig_ntl = sum(ntl_h for _, _, ntl_h in elig_held)
                        if tot_elig_ntl > 0.0:
                            unwind_frac = min(1.0, abs(rem_excess_net) / tot_elig_ntl)
                            stranded_unwinds: list[PlannedOrder] = []
                            for c_h, abs_sz_h, _ in elig_held:
                                bid_h, ask_h, _ = bbo[c_h]
                                mid_h = 0.5 * (bid_h + ask_h)
                                spec_h = meta[c_h]
                                close_sz_h = abs_sz_h * unwind_frac
                                is_full_h = unwind_frac >= 0.999
                                lim_px_h = _collared_reduce_only_px(
                                    unwind_side,
                                    bid_h,
                                    ask_h,
                                    spec_h.sz_decimals,
                                    ref_px=(reference_px or {}).get(c_h),
                                    max_collar_pct=limits.max_exit_oracle_collar_pct,
                                    apply_collar=healthy_margin_for_collar,
                                )
                                for u_ord in _emit_sliced_alo_leg(
                                    c_h,
                                    unwind_side,
                                    close_sz_h,
                                    lim_px_h,
                                    spec_h.sz_decimals,
                                    reduce_only=True,
                                    is_full_close=is_full_h,
                                    max_child_usd=limits.max_child_usd,
                                    min_order_usd=limits.min_order_usd,
                                    start_child_index=0,
                                    ref_px=mid_h,
                                ):
                                    if _allow_order_with_cancel_failed(u_ord):
                                        stranded_unwinds.append(u_ord)
                            if stranded_unwinds and sibling_open_orders_by_subaccount:
                                stranded_unwinds, stp_c_str = check_subaccount_stp_conflicts(
                                    stranded_unwinds,
                                    sibling_open_orders_by_subaccount,
                                    own_subaccount=subaccount_address or sleeve_id,
                                )
                                stp_conflicts.extend(stp_c_str)
                            surviving.extend(stranded_unwinds)

        def _order_liquidity_key(order: PlannedOrder) -> tuple[int, float]:
            ro_prio = 0 if order.reduce_only else 1
            c_ord = order.coin
            if book_depth_usd and c_ord in book_depth_usd:
                b_d, a_d = book_depth_usd[c_ord]
                return (ro_prio, float(b_d) + float(a_d))
            if book_tops and c_ord in book_tops:
                top_entry = book_tops[c_ord]
                top_mid = 0.5 * (float(top_entry[0]) + float(top_entry[1]))
                if len(top_entry) >= 4 and top_mid > 0.0:
                    return (ro_prio, (float(top_entry[2]) + float(top_entry[3])) * top_mid)
            if asset_ctxs and c_ord in asset_ctxs:
                ctx_obj = asset_ctxs[c_ord]
                day_vol = getattr(ctx_obj, "day_ntl_vlm", None)
                if day_vol is None and isinstance(ctx_obj, dict):
                    day_vol = ctx_obj.get("dayNtlVlm") or ctx_obj.get("day_ntl_vlm")
                if day_vol is not None:
                    try:
                        dv = float(day_vol)
                        if math.isfinite(dv):
                            return (ro_prio, dv)
                    except (TypeError, ValueError):
                        pass
            return (ro_prio, float("inf"))

        if len(surviving) > 1:
            surviving = sorted(surviving, key=_order_liquidity_key)
        if watchdog_reduce_only:
            surviving = [o for o in surviving if o.reduce_only]
        executable = surviving + orphan_unwinds
        two_leg_meta: dict[str, Any] | None = None
        has_paired_entries = (
            any(not o.reduce_only and o.side == "buy" for o in surviving)
            and any(not o.reduce_only and o.side == "sell" for o in surviving)
        )
        if (
            limits.two_leg_sequential_mode
            and not watchdog_reduce_only
            and fetch_account_fn is not None
            and not isinstance(adapter, DryRunAdapter)
            and has_paired_entries
        ):
            submitted_orders, placed, two_leg_meta = _execute_two_leg_sequential(
                adapter,
                surviving,
                orphan_unwinds,
                account=account,
                meta=meta,
                bbo=bbo,
                limits=limits,
                order_liquidity_key=_order_liquidity_key,
                fetch_account_fn=fetch_account_fn,
                fetch_bbo_fn=fetch_bbo_fn,
                fetch_reference_px_fn=fetch_reference_px_fn,
                fetch_book_depth_fn=fetch_book_depth_fn,
                reference_px=reference_px,
                book_depth_usd=book_depth_usd,
                now_ms=ts_now,
                eff_target_weights=eff_target_weights,
                high_water_mark_usd=hwm,
                capital_base_usd=capital_base_usd,
                eff_data_root=eff_data_root,
                pair_groups=pair_groups,
                foreign_coins=foreign,
                foreign_oids=foreign_oids,
                sibling_open_orders_by_subaccount=sibling_open_orders_by_subaccount,
                own_subaccount=subaccount_address or sleeve_id,
                poll_interval_s=two_leg_poll_interval_s,
                sleep_fn=sleep_fn,
                monotonic_fn=monotonic_fn,
            )
        else:
            submitted_orders = executable
            placed = _submit_alo_orders(adapter, submitted_orders, meta=meta)
        ok_count = sum(1 for r in placed if _order_record_succeeded(r))
        rejected_count = len(placed) - ok_count
        cycle_status = "order_rejected" if (submitted_orders and ok_count == 0 and rejected_count > 0) else "ok"
        summary = {
            "mode": cycle_mode,
            "status": cycle_status,
            "violations": cb_violations,
            "is_agent_wallet": getattr(adapter, "is_agent_wallet", None),
            "sleeve_id": sleeve_id,
            "subaccount_address": subaccount_address,
            "risk_config_sha256": compute_risk_config_hash(limits),
            "cancelled_count": cancelled_orders_count(cancelled),
            "placed_count": ok_count,
            "rejected_count": rejected_count,
            "total_notional_usd": _accepted_notional_usd(submitted_orders, placed),
            "orphan_unwind_count": len(orphan_unwinds),
            "cancel_failed_coins": sorted(cancel_failed),
            "oracle_band_blocked_coins": sorted(oracle_blocked),
            "thin_book_blocked_coins": sorted(thin_blocked),
            "universe_mismatch_coins": universe_mismatch_coins,
            "universe_parity_ok": len(universe_mismatch_coins) == 0,
            "paper_universe_count": len(paper_universe_list),
            "paper_dropped_coins": paper_dropped_coins,
            "l2_liquidity_rejections": l2_liquidity_rejections,
            "allowlist_blocked_coins": sorted(allowlist_blocked),
            "rejection_reasons": rejection_reasons,
            "toxic_asset_blocked_coins": sorted(toxic_blocked),
            "coin_stop_loss_triggered": coin_stop_loss_triggered,
            "coin_stop_loss_cooldown_coins": coin_sl_cooldown_coins,
            "high_water_mark_usd": hwm,
            "leverage_updates": leverage_updates,
            "blocked_isolated_coins": sorted(blocked_isolated_coins),
            "blocked_leverage_coins": sorted(blocked_leverage_coins),
            "skipped_unquoted_coins": skipped_unquoted,
            "orphan_positions": orphan_positions,
            "foreign_coins": sorted(foreign),
            "stp_conflicts": stp_conflicts,
            **({"two_leg_sequential": two_leg_meta} if two_leg_meta is not None else {}),
            **({"watchdog_reduce_only": True} if watchdog_reduce_only else {}),
            **account_fields,
            "orders": placed,
        }

    # Regulatory & real-time surveillance pre-trade context (47+ jurisdictions algo order audit standard)
    import hashlib as _hashlib

    scoped_bbo_coins = sorted((set(eff_target_weights.keys()) | set(account.positions_sz.keys())) & set(bbo.keys()))[:25]
    pre_trade_bbo_meta = {
        c: {
            "bid": round(float(bbo[c][0]), 8),
            "ask": round(float(bbo[c][1]), 8),
            "spread_bps": round(
                (float(bbo[c][1]) - float(bbo[c][0])) / max(0.5 * (float(bbo[c][0]) + float(bbo[c][1])), 1e-12) * 1e4,
                2,
            ),
        }
        for c in scoped_bbo_coins
    }
    risk_snap_hash = _hashlib.sha256(
        json.dumps(
            {
                "risk_config_sha256": summary.get("risk_config_sha256"),
                "equity_usd": account_fields.get("equity_usd"),
                "free_margin_usd": account_fields.get("free_margin_usd"),
                "drawdown_pct": account_fields.get("drawdown_pct"),
            },
            sort_keys=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()[:16]
    stp_list = summary.get("stp_conflicts") if isinstance(summary.get("stp_conflicts"), list) else []
    summary["target_weights"] = {
        str(c): round(float(w), 6)
        for c, w in (eff_target_weights or {}).items()
        if isinstance(w, (int, float)) and math.isfinite(float(w)) and abs(float(w)) > 1e-9
    }
    summary["surveillance_meta"] = {
        "algo_id": sleeve_id or "hl_testnet_alo_executor",
        "code_version": os.environ.get("APP_GIT_SHA", "local"),
        "decision_reason": str(summary.get("derisk_mode") or summary.get("status") or "rebalance"),
        "risk_snapshot_sha256": risk_snap_hash,
        "pre_trade_bbo": pre_trade_bbo_meta,
        "stp_prevented_coins": sorted({str(x.get("coin")) for x in stp_list if isinstance(x, dict) and x.get("coin")}),
    }

    if pair_groups is not None or pair_controller is not None:
        eff_ctrl_state_path: Path | None = pair_controller_state_path
        if eff_ctrl_state_path is None and pair_controller is None and audit_log_path is not None:
            eff_ctrl_state_path = audit_log_path.with_name("pair_controller_state.json")
        eff_ctrl = pair_controller
        if eff_ctrl is None:
            if eff_ctrl_state_path is not None:
                eff_ctrl = PairExecutionController.load_state(eff_ctrl_state_path)
                if pair_groups is not None:
                    eff_ctrl.sync_pair_groups(
                        pair_groups,
                        equity_usd=effective_perp_equity_usd(account),
                        opened_ms=ts_now,
                        foreign_coins=foreign,
                    )
            else:
                eff_ctrl = PairExecutionController.from_pair_groups(
                    pair_groups or (),
                    equity_usd=effective_perp_equity_usd(account),
                    opened_ms=ts_now,
                    foreign_coins=foreign,
                )
        elif pair_groups is not None:
            eff_ctrl.sync_pair_groups(
                pair_groups,
                equity_usd=effective_perp_equity_usd(account),
                opened_ms=ts_now,
                foreign_coins=foreign,
            )
        live_pos_usd: dict[str, float] = {}
        for c_pos, raw_sz in account.positions_sz.items():
            if c_pos in foreign:
                continue
            sz_f = float(raw_sz or 0.0)
            if abs(sz_f) <= 1e-12:
                continue
            if c_pos in account.position_notional_usd and abs(float(account.position_notional_usd[c_pos] or 0.0)) > 0.0:
                live_pos_usd[c_pos] = math.copysign(abs(float(account.position_notional_usd[c_pos])), sz_f)
            elif c_pos in bbo:
                live_pos_usd[c_pos] = sz_f * 0.5 * (float(bbo[c_pos][0]) + float(bbo[c_pos][1]))
            elif reference_px and c_pos in reference_px and float(reference_px[c_pos] or 0.0) > 0.0:
                live_pos_usd[c_pos] = sz_f * float(reference_px[c_pos])
        pair_evals = eff_ctrl.evaluate_pair_states(ts_now, live_pos_usd, bbo)
        if eff_ctrl_state_path is not None:
            eff_ctrl.save_state(eff_ctrl_state_path)
        eff_parity_groups: Sequence[dict[str, float]] | None = pair_groups
        if eff_parity_groups is None:
            eff_parity_groups = [
                st.target_notional_by_leg
                for st in eff_ctrl.pairs.values()
                if len(st.target_notional_by_leg) >= 2
            ]
        parity_audit = audit_paired_universe_parity(
            live_pos_usd,
            eff_parity_groups,
            paper_universe=paper_universe,
            foreign_coins=foreign,
        )
        summary["pair_controller_summary"] = {
            **eff_ctrl.summary(pair_evals),
            "paired_universe_parity": parity_audit,
        }

    if audit_log_path is not None:
        audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {"ts_ms": now_ms or int(time.time() * 1000), **summary}
        with audit_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
    return summary


def neutralize_target_weights(
    weights: dict[str, float],
    *,
    max_gross: float = 0.90,
    max_single_coin_weight: float = 0.25,
    max_alt_coin_weight: float = 0.0,
    fixed_net_weight: float = 0.0,
) -> dict[str, float]:
    """Re-center signed weights so ``sum(w) + fixed_net_weight == 0`` while honoring gross & per-coin caps.

    ``fixed_net_weight`` represents signed exposure locked in unquoted orphan positions that cannot
    be traded this cycle, keeping the *total* account dollar-neutral. When ``max_alt_coin_weight > 0``,
    non-major altcoins (outside ``LIQUID_MAJOR_COINS``) are capped at ``max_alt_coin_weight`` while
    liquid majors retain ``max_single_coin_weight``.
    """
    def _cap_for(coin: str) -> float:
        base_cap = float(max_single_coin_weight)
        alt_cap = float(max_alt_coin_weight)
        if alt_cap > 0.0 and str(coin or "").strip().upper() not in LIQUID_MAJOR_COINS:
            return min(base_cap, alt_cap) if base_cap > 0.0 else alt_cap
        return base_cap

    clean = {c: float(w) for c, w in weights.items() if math.isfinite(w) and abs(w) >= 1e-4}
    eff_fixed = float(fixed_net_weight) if math.isfinite(fixed_net_weight) else 0.0
    if len(clean) < 2:
        if len(clean) == 1:
            if max_gross < 1e-4:
                return {}
            c, w = next(iter(clean.items()))
            c_cap = _cap_for(c)
            cap = min(max_gross, c_cap) if c_cap > 0 else max_gross
            if abs(eff_fixed) >= 1e-4:
                # Offset locked orphan net exposure instead of ignoring fixed_net_weight on a 1-coin book.
                w = -eff_fixed
            if abs(w) > cap:
                w = math.copysign(cap, w)
            return {c: round(w, 6)} if abs(w) >= 1e-4 else {}
        return clean
    mean_w = (sum(clean.values()) + eff_fixed) / len(clean)
    centered = {c: w - mean_w for c, w in clean.items()}
    if max_alt_coin_weight > 0.0:
        # Active-set waterfilling projection: cap non-major altcoins at max_alt_coin_weight while
        # keeping sum(centered) + eff_fixed == 0 across unpinned coins.
        if max_gross >= 0 and sum(abs(w) for w in centered.values()) > max_gross and sum(abs(w) for w in centered.values()) > 1e-9:
            g_scale = max_gross / sum(abs(w) for w in centered.values())
            centered = {c: w * g_scale for c, w in centered.items()}
        pinned: dict[str, float] = {}
        working = dict(centered)
        for _ in range(len(working) + 2):
            free_coins = [c for c in working if c not in pinned]
            if not free_coins:
                break
            resid = (sum(pinned.values()) + sum(working[c] for c in free_coins) + eff_fixed) / len(free_coins)
            for c in free_coins:
                working[c] -= resid
            newly_pinned = False
            for c in free_coins:
                c_cap = _cap_for(c)
                if c_cap > 0 and abs(working[c]) > c_cap + 1e-9:
                    pinned[c] = math.copysign(c_cap, working[c])
                    working[c] = pinned[c]
                    newly_pinned = True
            if not newly_pinned:
                break
        centered = working
        gross_now = sum(abs(w) for w in centered.values())
        if gross_now > max_gross + 1e-9 and gross_now > 1e-9:
            s_g = max_gross / gross_now
            centered = {c: w * s_g for c, w in centered.items()}
        target_sum = -eff_fixed
        pos_sum = sum(w for w in centered.values() if w > 0)
        neg_sum = -sum(w for w in centered.values() if w < 0)
        net_now = pos_sum - neg_sum
        if abs(eff_fixed) <= 1e-6 and (pos_sum <= 1e-9 or neg_sum <= 1e-9) and abs(net_now) > 1e-5:
            return {}
        if net_now > target_sum + 1e-5 and pos_sum > 1e-9:
            want_pos = max(0.0, neg_sum + target_sum)
            s_pos = want_pos / pos_sum
            centered = {c: (w * s_pos if w > 0 else w) for c, w in centered.items()}
        elif net_now < target_sum - 1e-5 and neg_sum > 1e-9:
            want_neg = max(0.0, pos_sum - target_sum)
            s_neg = want_neg / neg_sum
            centered = {c: (w * s_neg if w < 0 else w) for c, w in centered.items()}
    else:
        gross = sum(abs(w) for w in centered.values())
        max_abs = max((abs(w) for w in centered.values()), default=0.0)
        scale = 1.0
        if gross > max_gross and gross > 1e-9:
            scale = min(scale, max_gross / gross)
        if max_single_coin_weight > 0 and max_abs > max_single_coin_weight:
            scale = min(scale, max_single_coin_weight / max_abs)
        if scale < 1.0:
            centered = {c: w * scale for c, w in centered.items()}
            # Re-adjust mean if scaled down while offsetting a non-zero fixed_net_weight
            if abs(eff_fixed) > 1e-6 and len(centered) >= 2:
                rem_shift = (sum(centered.values()) + eff_fixed) / len(centered)
                shifted = {c: w - rem_shift for c, w in centered.items()}
                if (
                    sum(abs(w) for w in shifted.values()) <= max_gross + 1e-6
                    and max((abs(w) for w in shifted.values()), default=0.0) <= (max_single_coin_weight or 1e9) + 1e-6
                ):
                    centered = shifted
    out = {c: round(w, 6) for c, w in centered.items() if abs(w) >= 1e-4}
    out = {
        c: (math.copysign(_cap_for(c), w) if (_cap_for(c) > 0 and abs(w) > _cap_for(c)) else w)
        for c, w in out.items()
    }
    return out


def format_testnet_telegram_rich_html(
    account: AccountSnapshot,
    result: dict[str, Any],
    bbo: dict[str, tuple[float, float, int]],
    *,
    hwm_usd: float,
) -> str:
    """Format a plain-Russian Telegram Rich HTML table for a live Hyperliquid Testnet cycle."""
    dt = datetime.now(tz=timezone.utc)
    date_str = dt.strftime("%d.%m.%Y")
    time_str = dt.strftime("%H:%M UTC")
    dd_pct = (1.0 - account.equity_usd / hwm_usd) * 100.0 if hwm_usd > 0 else 0.0
    status = str(result.get("status", "ok"))
    status_icon = "🟢" if status == "ok" else "🛑"

    parts = [
        f"<h1>🧪 Hyperliquid Testnet · {html.escape(date_str)}</h1>",
        (
            f"<p>{status_icon} <b>Баланс Testnet:</b> ${account.equity_usd:,.2f} "
            f"(пик ${hwm_usd:,.2f}, просадка {dd_pct:.2f}%)<br>"
            f"<b>Цикл ({html.escape(time_str)}):</b> отменено {int(result.get('cancelled_count', 0))} · "
            f"выставлено ALO: <b>{int(result.get('placed_count', 0))}</b> "
            f"(на ${float(result.get('total_notional_usd', 0.0)):,.0f})</p>"
        ),
    ]
    if result.get("violations"):
        parts.append(f"<p><b>⚠️ Kill-switch:</b> {html.escape(', '.join(result['violations']))}</p>")
        derisk_txt = {
            "flatten": "закрытие всех позиций (reduce-only)",
            "reduce_only": "только сокращение позиций (reduce-only)",
            "orphan_unwind_only": "закрытие позиций без стакана по oracle (reduce-only)",
        }.get(str(result.get("derisk_mode") or ""))
        if derisk_txt:
            parts.append(f"<p><b>🛡 Снижение риска:</b> {html.escape(derisk_txt)}</p>")
    if result.get("skipped_unquoted_coins"):
        parts.append(
            f"<p><b>ℹ️ Пропущены (пустой стакан Testnet):</b> "
            f"{html.escape(', '.join(result['skipped_unquoted_coins']))}</p>"
        )
    if result.get("thin_book_blocked_coins"):
        parts.append(
            f"<p><b>🛡 Блок тонкого стакана (спред/глубина):</b> "
            f"{html.escape(', '.join(result['thin_book_blocked_coins']))}</p>"
        )

    orders = result.get("orders") or []
    if orders:
        rows = [
            "<tr>"
            '<th align="left">Монета</th>'
            '<th align="left">Ордер ALO</th>'
            '<th align="right">Сумма</th>'
            '<th align="right">Цена</th>'
            '<th align="left">Статус</th>'
            "</tr>"
        ]
        for rec in orders[:12]:
            o = rec.get("order") or rec
            side_txt = "🟢 Купить" if o.get("side") == "buy" else "🔴 Продать"
            resp = rec.get("response") or {}
            st_txt = str(resp.get("status", rec.get("status", "ok"))) if isinstance(resp, dict) else str(resp)
            if isinstance(resp, dict):
                statuses, err_msg = extract_hl_order_statuses(resp)
                if err_msg is not None:
                    st_txt = f"err: {err_msg[:60]}"
                elif statuses and isinstance(statuses[0], dict):
                    st_txt = next(iter(statuses[0].keys()))
            rows.append(
                "<tr>"
                f'<td align="left"><b>{html.escape(str(o.get("coin", "")))}</b></td>'
                f'<td align="left">{html.escape(side_txt)}</td>'
                f'<td align="right">${float(o.get("notional_usd", 0.0)):,.0f}</td>'
                f'<td align="right">${float(o.get("limit_px", 0.0)):,.4g}</td>'
                f'<td align="left">{html.escape(st_txt)}</td>'
                "</tr>"
            )
        parts.append('<table bordered striped>' + "".join(rows) + "</table>")

    parts.append("<footer>Hyperliquid Testnet (mock USDC) · post-only ALO · реальные деньги не используются</footer>")
    return "".join(parts)


def _safe_finite_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool) or type(val).__name__ in ("bool", "bool_"):
        return default
    try:
        x = float(val)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def stat_arb_state_to_pair_weights(stat_arb_state_json: Path) -> list[dict[str, float]]:
    """Return per-pair signed target weight dicts from open Stat-Arb paper positions."""
    if not stat_arb_state_json.is_file():
        return []
    try:
        st = json.loads(stat_arb_state_json.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return []
    if not isinstance(st, dict):
        return []
    equity = _safe_finite_float(st.get("equity_usd"), 0.0)
    if equity <= 0.0:
        return []
    positions = st.get("positions")
    if not isinstance(positions, dict):
        return []
    pairs: list[dict[str, float]] = []
    for pos in positions.values():
        if not isinstance(pos, dict):
            continue
        coin_a = str(pos.get("coin_a") or "").strip()
        coin_b = str(pos.get("coin_b") or "").strip()
        raw_sign = pos.get("sign_a")
        sign_a = 1.0 if raw_sign is None else _safe_finite_float(raw_sign, float("nan"))
        if not math.isfinite(sign_a):
            continue
        if sign_a == 0.0:
            sign_a = 1.0
        ntl_a = abs(_safe_finite_float(pos.get("notional_a_usd"), 0.0))
        ntl_b = abs(_safe_finite_float(pos.get("notional_b_usd"), 0.0))
        if not (coin_a and coin_b and coin_a != coin_b and ntl_a > 0.0 and ntl_b > 0.0):
            continue
        w_a = (sign_a * ntl_a) / equity
        w_b = -(sign_a * ntl_b) / equity
        if not (math.isfinite(w_a) and math.isfinite(w_b)):
            continue
        pair_w: dict[str, float] = {coin_a: w_a, coin_b: w_b}
        if len(pair_w) >= 2:
            pairs.append(pair_w)
    return pairs


def stat_arb_state_to_target_weights(stat_arb_state_json: Path) -> dict[str, float]:
    """Build zero-beta per-coin target weights from open Stat-Arb paper pairs (netting shared legs)."""
    net_w: dict[str, float] = {}
    for pair_w in stat_arb_state_to_pair_weights(stat_arb_state_json):
        for coin, w in pair_w.items():
            net_w[coin] = net_w.get(coin, 0.0) + w
    return {c: round(v, 6) for c, v in net_w.items() if abs(v) >= 1e-4}


def spot_perp_state_to_target_weights(spot_perp_state_json: Path) -> dict[str, float]:
    """Build per-coin perp target weights from open Spot-Perp paper carry positions."""
    if not spot_perp_state_json.is_file():
        return {}
    try:
        st = json.loads(spot_perp_state_json.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    if not isinstance(st, dict):
        return {}
    equity = _safe_finite_float(st.get("equity_usd"), 0.0)
    if equity <= 0.0:
        return {}
    positions = st.get("positions")
    if not isinstance(positions, dict):
        return {}
    net_usd: dict[str, float] = {}
    for key, pos in positions.items():
        if not isinstance(pos, dict):
            continue
        coin = str(pos.get("base_symbol") or key or "").strip()
        perp_ntl = abs(_safe_finite_float(pos.get("perp_notional_usd"), 0.0))
        if coin and perp_ntl > 0.0:
            sign = 1.0 if str(pos.get("direction") or "forward").strip().lower() == "reverse" else -1.0
            net_usd[coin] = net_usd.get(coin, 0.0) + sign * perp_ntl
    return {c: round(v / equity, 6) for c, v in net_usd.items() if math.isfinite(v) and abs(v / equity) >= 1e-4}


def xs_funding_shock_state_to_target_weights(
    state_json: Path,
    *,
    max_gross_leverage: float = 1.0,
) -> dict[str, float]:
    """Convert ``hl_xs_funding_shock_paper/state.json`` open positions into signed per-coin target weights."""
    if not state_json.is_file():
        return {}
    try:
        st = json.loads(state_json.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    if not isinstance(st, dict):
        return {}
    eq = max(_safe_finite_float(st.get("equity_usd"), 100_000.0), 1.0)
    positions = st.get("positions")
    if not isinstance(positions, dict):
        return {}
    raw: dict[str, float] = {}
    for coin_k, pos in positions.items():
        if not isinstance(pos, dict):
            continue
        coin = str(pos.get("coin") or coin_k).strip()
        if not coin:
            continue
        w_val = _safe_finite_float(pos.get("weight"), 0.0)
        if abs(w_val) < 1e-6:
            signed_ntl = _safe_finite_float(pos.get("signed_notional_usd"), 0.0)
            if abs(signed_ntl) < 1e-6:
                ntl = abs(_safe_finite_float(pos.get("notional_usd"), 0.0))
                side_s = str(pos.get("side") or "").strip().lower()
                sgn = -1.0 if side_s in {"short", "sell"} else (1.0 if side_s in {"long", "buy"} else 0.0)
                signed_ntl = sgn * ntl
            w_val = signed_ntl / eq
        if abs(w_val) >= 1e-4:
            raw[coin] = raw.get(coin, 0.0) + w_val
    gross = sum(abs(v) for v in raw.values())
    if max_gross_leverage > 0.0 and gross > max_gross_leverage:
        scale = max_gross_leverage / gross
        raw = {c: v * scale for c, v in raw.items()}
    return {c: round(v, 6) for c, v in raw.items() if abs(v) >= 1e-4}


def resolve_effective_signal_source(
    state_json: Path | None,
    *,
    signal_source: str | None = None,
    stat_arb_state_json: Path | None = None,
    spot_perp_state_json: Path | None = None,
    xs_funding_shock_state_json: Path | None = None,
) -> str:
    """Resolve effective target signal source ('stat_arb', 'spot_perp', 'xs_funding_shock', composite, or 'metamodel')."""
    eff_src = (
        signal_source.strip().lower()
        if signal_source and signal_source.strip()
        else os.environ.get("HL_TESTNET_SIGNAL_SOURCE", "").strip().lower()
    )
    if eff_src:
        return eff_src
    if stat_arb_state_json is not None and stat_arb_state_json.is_file():
        return "stat_arb"
    if xs_funding_shock_state_json is not None and xs_funding_shock_state_json.is_file():
        return "xs_funding_shock"
    if (
        spot_perp_state_json is not None
        and spot_perp_state_json.is_file()
        and not (state_json is not None and state_json.is_file())
    ):
        return "spot_perp"
    return "metamodel"


def resolve_executor_target_weights(
    state_json: Path | None,
    targets_str: str | None,
    *,
    signal_source: str | None = None,
    stat_arb_state_json: Path | None = None,
    spot_perp_state_json: Path | None = None,
    xs_funding_shock_state_json: Path | None = None,
) -> dict[str, float]:
    """Resolve per-coin executor target weights from explicit CLI override, Spot-Perp/Stat-Arb/XS-Funding-Shock, or Metamodel state."""
    if targets_str:
        out: dict[str, float] = {}
        for part in targets_str.split(","):
            if "=" not in part:
                continue
            coin, w = part.split("=", 1)
            out[coin.strip()] = float(w.strip())
        return out

    eff_src = resolve_effective_signal_source(
        state_json,
        signal_source=signal_source,
        stat_arb_state_json=stat_arb_state_json,
        spot_perp_state_json=spot_perp_state_json,
        xs_funding_shock_state_json=xs_funding_shock_state_json,
    )

    if eff_src == "stat_arb":
        if stat_arb_state_json is None:
            raise ValueError("stat_arb_state_json is required when signal_source='stat_arb'")
        return stat_arb_state_to_target_weights(stat_arb_state_json)

    if eff_src == "xs_funding_shock":
        if xs_funding_shock_state_json is None:
            raise ValueError("xs_funding_shock_state_json is required when signal_source='xs_funding_shock'")
        return xs_funding_shock_state_to_target_weights(xs_funding_shock_state_json)

    if eff_src in {"stat_arb+xs_funding_shock", "xs_funding_shock+stat_arb"}:
        if stat_arb_state_json is None and xs_funding_shock_state_json is None:
            raise ValueError("stat_arb_state_json or xs_funding_shock_state_json is required for composite signal_source")
        combined_sa_xs: dict[str, float] = {}
        if stat_arb_state_json is not None:
            for c, w in stat_arb_state_to_target_weights(stat_arb_state_json).items():
                combined_sa_xs[c] = combined_sa_xs.get(c, 0.0) + w
        if xs_funding_shock_state_json is not None:
            for c, w in xs_funding_shock_state_to_target_weights(xs_funding_shock_state_json).items():
                combined_sa_xs[c] = combined_sa_xs.get(c, 0.0) + w
        return {c: round(w, 6) for c, w in combined_sa_xs.items() if abs(w) >= 1e-4}

    if eff_src == "spot_perp":
        if spot_perp_state_json is None:
            raise ValueError("spot_perp_state_json is required when signal_source='spot_perp'")
        return spot_perp_state_to_target_weights(spot_perp_state_json)

    if eff_src in {"spot_perp+stat_arb", "stat_arb+spot_perp"}:
        if spot_perp_state_json is None and stat_arb_state_json is None:
            raise ValueError("spot_perp_state_json or stat_arb_state_json is required for composite signal_source")
        combined: dict[str, float] = {}
        if spot_perp_state_json is not None:
            for c, w in spot_perp_state_to_target_weights(spot_perp_state_json).items():
                combined[c] = combined.get(c, 0.0) + w
        if stat_arb_state_json is not None:
            for c, w in stat_arb_state_to_target_weights(stat_arb_state_json).items():
                combined[c] = combined.get(c, 0.0) + w
        return {c: round(w, 6) for c, w in combined.items() if abs(w) >= 1e-4}

    if state_json is not None and state_json.is_file():
        try:
            st = json.loads(state_json.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return {}
        if not isinstance(st, dict):
            return {}
        positions = st.get("positions")
        if not isinstance(positions, dict):
            return {}
        out: dict[str, float] = {}
        for coin, p in positions.items():
            if not isinstance(p, dict):
                continue
            w = _safe_finite_float(p.get("hl_weight"), 0.0)
            if abs(w) >= 1e-4:
                out[coin] = w
        return out
    raise ValueError(f"no target weights: {state_json} not found and --targets not given")


def reconcile_unhedged_leg_imbalance(
    adapter: ExchangeAdapter,
    meta: dict[str, AssetSpec],
    target_weights: dict[str, float],
    *,
    fetch_account_fn: Callable[[], AccountSnapshot],
    fetch_bbo_fn: Callable[[list[str]], dict[str, tuple[float, float, int]]],
    fetch_reference_px_fn: Callable[[], dict[str, float]] | None = None,
    fetch_book_depth_fn: Callable[[list[str]], dict[str, BookDepthUSD]] | None = None,
    limits: RiskLimits | None = None,
    leg_chase_timeout_s: float = 30.0,
    leg_chase_mid_shift_bps: float = 4.0,
    max_unhedged_leg_usd: float = 25.0,
    max_residual_delta_pct_nav: float = 0.0,
    residual_hedge_fallback_coins: tuple[str, ...] = ("BTC", "ETH"),
    enable_beta_hedge_fallback: bool = False,
    allow_entry_orders: bool = True,
    force_residual_unwind: bool = False,
    max_fallback_children: int = 10,
    poll_interval_s: float = 2.0,
    foreign_coins: set[str] | None = None,
    initial_bbo: dict[str, tuple[float, float, int]] | None = None,
    pair_groups: Sequence[dict[str, float]] | None = None,
    cancel_unconfirmed_coins: set[str] | None = None,
    sibling_open_orders_by_subaccount: dict[str, list[dict[str, Any]]] | None = None,
    own_subaccount: str | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Wait up to ``leg_chase_timeout_s`` for paired ALO legs to balance; chase or unwind if unhedged.

    Never mixes IOC orders into ``place_bulk_alo_orders``: any leg-chase, tight-spread
    reduce-only unwind, or residual beta fallback hedge uses a separate ``adapter.place_ioc_order(...)``
    call, while wide-spread unwinds fall back to passive oracle-collared ``adapter.place_alo_order(...)``.
    """
    eff_limits = limits or RiskLimits()
    foreign = set(foreign_coins or ())

    def _reconcile_ioc_passes_stp(ord_cand: PlannedOrder) -> bool:
        if not sibling_open_orders_by_subaccount:
            return True
        from hl_quant.hl_portfolio_netting import check_subaccount_stp_conflicts

        kept, conflicts = check_subaccount_stp_conflicts(
            [ord_cand],
            sibling_open_orders_by_subaccount,
            own_subaccount=own_subaccount,
        )
        if conflicts or not kept:
            actions.append(
                {
                    "action": "ioc_stp_blocked",
                    "order": ord_cand.to_dict(),
                    "conflicts": len(conflicts),
                }
            )
            return False
        return True
    unconfirmed_cancel_set = {str(c) for c in (cancel_unconfirmed_coins or set()) if c and str(c) not in foreign}
    has_long = any(float(w) > 1e-9 for c, w in target_weights.items() if c not in foreign)
    has_short = any(float(w) < -1e-9 for c, w in target_weights.items() if c not in foreign)
    if (
        not (has_long and has_short)
        and not (enable_beta_hedge_fallback and max_residual_delta_pct_nav > 0.0)
        and not force_residual_unwind
        and not unconfirmed_cancel_set
    ):
        return {"status": "not_paired", "imbalance_usd": 0.0, "actions": []}

    def _eff_max_imbalance(eq: float) -> float:
        if max_residual_delta_pct_nav > 0.0:
            pct_usd = max(0.0, eq) * (float(max_residual_delta_pct_nav) / 100.0)
            if max_unhedged_leg_usd > 0.0:
                return max(eff_limits.min_order_usd, min(float(max_unhedged_leg_usd), pct_usd))
            return max(eff_limits.min_order_usd, pct_usd)
        return float(max_unhedged_leg_usd)

    def _compute_imbalance(acct: AccountSnapshot, bbo_snap: dict[str, tuple[float, float, int]]) -> tuple[float, float]:
        perp_eq = max(0.0, effective_perp_equity_usd(acct))
        managed = (set(target_weights.keys()) | set(acct.positions_sz.keys())) - foreign
        net_usd = 0.0
        for c in managed:
            sz = float(acct.positions_sz.get(c, 0.0) or 0.0)
            if abs(sz) <= 1e-12:
                continue
            if c in acct.position_notional_usd and abs(float(acct.position_notional_usd[c])) > 0.0:
                net_usd += float(acct.position_notional_usd[c])
            elif c in bbo_snap:
                mid_p = 0.5 * (bbo_snap[c][0] + bbo_snap[c][1])
                net_usd += sz * mid_p
        expected_net = perp_eq * sum(float(w) for c, w in target_weights.items() if c not in foreign)
        return net_usd - expected_net, perp_eq

    start_t = monotonic_fn()
    acct = fetch_account_fn()
    actions: list[dict[str, Any]] = []
    # Retry cancellation on any first-leg coins whose cancellation was unconfirmed during sequential entry.
    unconfirmed_still_resting = False
    if unconfirmed_cancel_set:
        unconf_open = [
            o
            for o in acct.open_orders
            if str(o.get("coin") or "") in unconfirmed_cancel_set and not bool(o.get("reduceOnly"))
        ]
        if unconf_open:
            try:
                adapter.cancel_all_open_orders(unconf_open, fast=True)
            except Exception:
                pass
            actions.append({"action": "retry_cancel_unconfirmed_first_leg", "count": len(unconf_open)})
            acct = fetch_account_fn()
            unconfirmed_still_resting = any(
                str(o.get("coin") or "") in unconfirmed_cancel_set and not bool(o.get("reduceOnly"))
                for o in acct.open_orders
            )
    managed_coins = sorted((set(target_weights.keys()) | set(acct.positions_sz.keys())) - foreign)
    bbo_snap: dict[str, tuple[float, float, int]] = dict(initial_bbo) if isinstance(initial_bbo, dict) else {}
    ref_mids: dict[str, float] = {}
    if isinstance(initial_bbo, dict):
        for c_m, q_m in initial_bbo.items():
            if isinstance(q_m, (tuple, list)) and len(q_m) >= 2 and q_m[0] > 0.0 and q_m[1] > 0.0:
                ref_mids[c_m] = 0.5 * (float(q_m[0]) + float(q_m[1]))
    eff_mid_shift_bps = max(0.0, float(leg_chase_mid_shift_bps))
    imbalance_usd, perp_eq = _compute_imbalance(acct, bbo_snap)

    while abs(imbalance_usd) > _eff_max_imbalance(perp_eq):
        managed_open = [
            o
            for o in acct.open_orders
            if str(o.get("coin") or "") not in foreign and str(o.get("coin") or "") in target_weights
        ]
        elapsed = monotonic_fn() - start_t
        if elapsed >= leg_chase_timeout_s or not managed_open:
            break
        if eff_mid_shift_bps > 0.0 and not ref_mids and managed_coins:
            try:
                init_bbo = fetch_bbo_fn(managed_coins)
                if isinstance(init_bbo, dict):
                    bbo_snap = init_bbo
                    for c_m, q_m in init_bbo.items():
                        if isinstance(q_m, (tuple, list)) and len(q_m) >= 2 and q_m[0] > 0.0 and q_m[1] > 0.0:
                            ref_mids[c_m] = 0.5 * (float(q_m[0]) + float(q_m[1]))
            except Exception:
                pass
        sleep_fn(min(max(0.05, poll_interval_s), max(0.0, leg_chase_timeout_s - elapsed)))
        acct = fetch_account_fn()
        if eff_mid_shift_bps > 0.0 and ref_mids and managed_coins:
            try:
                cur_bbo = fetch_bbo_fn(managed_coins)
                if isinstance(cur_bbo, dict) and cur_bbo:
                    bbo_snap = cur_bbo
                    mid_shifted = False
                    for c_m, ref_m in ref_mids.items():
                        q_m = cur_bbo.get(c_m)
                        if ref_m > 0.0 and isinstance(q_m, (tuple, list)) and len(q_m) >= 2 and q_m[0] > 0.0 and q_m[1] > 0.0:
                            cur_mid = 0.5 * (float(q_m[0]) + float(q_m[1]))
                            if abs(cur_mid - ref_m) / ref_m * 10_000.0 >= eff_mid_shift_bps:
                                mid_shifted = True
                                break
                    if mid_shifted:
                        imbalance_usd, perp_eq = _compute_imbalance(acct, bbo_snap)
                        break
            except Exception:
                pass
        imbalance_usd, perp_eq = _compute_imbalance(acct, bbo_snap)

    if abs(imbalance_usd) <= _eff_max_imbalance(perp_eq):
        return {
            "status": "cancel_unconfirmed" if unconfirmed_still_resting else "hedged",
            "imbalance_usd": round(imbalance_usd, 2),
            "actions": actions,
        }

    # Cancel remaining unfilled ALO orders on imbalanced managed target coins before chasing or unwinding.
    # When disjoint ``pair_groups`` are supplied, preserve resting orders on already-balanced pairs AND
    # exclude those preserved coins from subsequent IOC chasing/unwinding so resting orders cannot double-fill.
    managed_open = [
        o
        for o in acct.open_orders
        if str(o.get("coin") or "") not in foreign and str(o.get("coin") or "") in target_weights
    ]
    preserved_pair_coins: set[str] = set()
    if pair_groups:
        coin_freq: dict[str, int] = {}
        valid_pairs: list[dict[str, float]] = []
        for pw in pair_groups:
            if not isinstance(pw, dict):
                continue
            pw_cs = [c for c, w in pw.items() if c not in foreign and abs(float(w or 0.0)) > 1e-9]
            if len(pw_cs) >= 2:
                valid_pairs.append(pw)
                for c in pw_cs:
                    coin_freq[c] = coin_freq.get(c, 0) + 1
        balanced_pair_coins: set[str] = set()
        pair_tol = min(float(eff_limits.min_order_usd), _eff_max_imbalance(perp_eq))
        for pw in valid_pairs:
            pw_cs = [c for c, w in pw.items() if c not in foreign and abs(float(w or 0.0)) > 1e-9]
            if any(coin_freq.get(c, 0) > 1 for c in pw_cs):
                continue
            p_net = 0.0
            for c_p in pw_cs:
                sz_p = float(acct.positions_sz.get(c_p, 0.0) or 0.0)
                if abs(sz_p) <= 1e-12:
                    continue
                if c_p in acct.position_notional_usd and abs(float(acct.position_notional_usd[c_p])) > 0.0:
                    p_net += float(acct.position_notional_usd[c_p])
                elif c_p in bbo_snap:
                    p_net += sz_p * 0.5 * (bbo_snap[c_p][0] + bbo_snap[c_p][1])
            p_exp = perp_eq * sum(float(pw[c_p]) for c_p in pw_cs)
            if abs(p_net - p_exp) <= pair_tol:
                balanced_pair_coins.update(pw_cs)
        if balanced_pair_coins:
            preserved_pair_coins = set(balanced_pair_coins)
            managed_open = [o for o in managed_open if str(o.get("coin") or "") not in preserved_pair_coins]
    cancel_unconfirmed_coins: set[str] = set()
    if managed_open:
        managed_open_coins = {
            str(o.get("coin") or "")
            for o in managed_open
            if str(o.get("coin") or "") and not bool(o.get("reduceOnly"))
        }
        adapter.cancel_all_open_orders(managed_open, fast=True)
        acct = fetch_account_fn()
        cancel_unconfirmed_coins = {
            str(o.get("coin") or "")
            for o in acct.open_orders
            if str(o.get("coin") or "") in managed_open_coins and not bool(o.get("reduceOnly"))
        }
        if cancel_unconfirmed_coins:
            unconfirmed_still_resting = True

    bbo_coins = sorted(
        set(managed_coins)
        | ({c for c in residual_hedge_fallback_coins if c not in foreign} if enable_beta_hedge_fallback else set())
    )
    bbo_snap = fetch_bbo_fn(bbo_coins)
    ref_px = fetch_reference_px_fn() if fetch_reference_px_fn is not None else {}
    depth_snap = fetch_book_depth_fn(bbo_coins) if fetch_book_depth_fn is not None else None
    imbalance_usd, perp_eq = _compute_imbalance(acct, bbo_snap)
    if abs(imbalance_usd) <= _eff_max_imbalance(perp_eq):
        return {
            "status": "cancel_unconfirmed" if unconfirmed_still_resting else "hedged",
            "imbalance_usd": round(imbalance_usd, 2),
            "actions": actions,
        }

    # 1) Try chasing the missing opposing leg with a separate IOC order if spread & oracle dev pass gates.
    for c, w in sorted(target_weights.items()):
        if not allow_entry_orders:
            break
        if abs(imbalance_usd) <= _eff_max_imbalance(perp_eq):
            break
        if c in foreign or c in preserved_pair_coins or c in cancel_unconfirmed_coins or c not in meta or c not in bbo_snap:
            continue
        bid, ask, _ = bbo_snap[c]
        mid = 0.5 * (bid + ask)
        if mid <= 0.0:
            continue
        cur_sz = float(acct.positions_sz.get(c, 0.0) or 0.0)
        target_sz = (perp_eq * float(w)) / mid
        delta_sz = target_sz - cur_sz
        delta_usd = delta_sz * mid
        if delta_usd * imbalance_usd >= 0.0:
            continue
        chase_usd = min(abs(delta_usd), abs(imbalance_usd))
        if chase_usd < eff_limits.min_order_usd:
            continue
        spread_bps = (ask - bid) / mid * 10_000.0
        if eff_limits.max_entry_spread_bps > 0.0 and spread_bps > eff_limits.max_entry_spread_bps:
            continue
        r_px = float(ref_px.get(c, 0.0) or 0.0)
        coin_dev_cap = _effective_entry_oracle_dev_cap(c, eff_limits)
        if coin_dev_cap > 0.0 and r_px > 0.0:
            if abs(mid - r_px) / r_px * 100.0 > coin_dev_cap:
                continue
        if depth_snap is not None and (eff_limits.min_entry_top5_depth_usd > 0.0 or eff_limits.min_entry_depth_order_mult > 0.0):
            if c not in depth_snap:
                continue
            bid_d, ask_d = depth_snap[c]
            req_d = max(float(eff_limits.min_entry_top5_depth_usd), chase_usd * max(0.0, float(eff_limits.min_entry_depth_order_mult)))
            if not (math.isfinite(bid_d) and math.isfinite(ask_d)) or bid_d < req_d or ask_d < req_d:
                continue
        side = "buy" if delta_sz > 0 else "sell"
        spec = meta[c]
        eff_ioc_collar_bps = (
            min(float(eff_limits.ioc_chase_slippage_bps), float(eff_limits.max_ioc_slippage_bps))
            if float(eff_limits.max_ioc_slippage_bps) > 0.0
            else float(eff_limits.ioc_chase_slippage_bps)
        )
        cross_px = _ioc_cross_price(
            side,
            bid,
            ask,
            spec.sz_decimals,
            collar_bps=eff_ioc_collar_bps,
            ref_px=r_px,
            max_oracle_dev_pct=coin_dev_cap,
        )
        sz_denom = max(mid, cross_px) if side == "buy" else mid
        sz_rounded = round_hl_size(chase_usd / sz_denom, spec.sz_decimals)
        if sz_rounded <= 0.0 or sz_rounded * cross_px < eff_limits.min_order_usd:
            continue
        ord_ioc = PlannedOrder(
            coin=c,
            side=side,
            limit_px=cross_px,
            sz=sz_rounded,
            notional_usd=round(sz_rounded * cross_px, 2),
            tif="Ioc",
            reduce_only=False,
        )
        if not _reconcile_ioc_passes_stp(ord_ioc):
            continue
        resp = adapter.place_ioc_order(ord_ioc)
        actions.append({"action": "chase_ioc", "order": ord_ioc.to_dict(), "response": resp})
        if _order_record_succeeded(resp):
            acct_after = fetch_account_fn()
            refreshed_imb, refreshed_eq = _compute_imbalance(acct_after, bbo_snap)
            if abs(refreshed_imb - imbalance_usd) > 1e-6:
                acct = acct_after
                imbalance_usd = refreshed_imb
                perp_eq = refreshed_eq
            else:
                confirmed_sz, has_statuses = _extract_ioc_filled_sz(resp)
                if has_statuses:
                    if confirmed_sz > 0.0:
                        imbalance_usd += (confirmed_sz * mid) if side == "buy" else -(confirmed_sz * mid)
                else:
                    imbalance_usd += (sz_rounded * mid) if side == "buy" else -(sz_rounded * mid)

    if abs(imbalance_usd) <= _eff_max_imbalance(perp_eq):
        return {"status": "chased_ioc", "imbalance_usd": round(imbalance_usd, 2), "actions": actions}

    # 2) Unwind the filled/excess leg with reduce_only=True (IOC if spread tight, else oracle-collared ALO).
    unwind_statuses: list[str] = []
    resting_alo_unwind_coins: set[str] = set()
    for c in managed_coins:
        if abs(imbalance_usd) <= _eff_max_imbalance(perp_eq):
            break
        if c in preserved_pair_coins or c not in meta or c not in bbo_snap:
            continue
        cur_sz = float(acct.positions_sz.get(c, 0.0) or 0.0)
        if abs(cur_sz) <= 1e-12:
            continue
        if (imbalance_usd > 0.0 and cur_sz <= 0.0) or (imbalance_usd < 0.0 and cur_sz >= 0.0):
            continue
        bid, ask, _ = bbo_snap[c]
        mid = 0.5 * (bid + ask)
        if mid <= 0.0:
            continue
        spec = meta[c]
        unwind_usd = min(abs(cur_sz) * mid, abs(imbalance_usd))
        sz_rounded = min(abs(cur_sz), round_hl_size(unwind_usd / mid, spec.sz_decimals))
        if sz_rounded <= 0.0 or sz_rounded * mid < eff_limits.min_order_usd:
            if abs(cur_sz) * mid >= eff_limits.min_order_usd:
                sz_rounded = round_hl_size(abs(cur_sz), spec.sz_decimals)
            else:
                continue
        side = "sell" if cur_sz > 0 else "buy"
        spread_bps = (ask - bid) / mid * 10_000.0
        tight_spread_bps = eff_limits.max_entry_spread_bps if eff_limits.max_entry_spread_bps > 0.0 else 10.0
        r_px = float(ref_px.get(c, 0.0) or 0.0)
        if spread_bps <= tight_spread_bps:
            eff_unwind_collar_bps = (
                min(float(eff_limits.ioc_chase_slippage_bps), float(eff_limits.max_ioc_slippage_bps))
                if float(eff_limits.max_ioc_slippage_bps) > 0.0
                else float(eff_limits.ioc_chase_slippage_bps)
            )
            cross_px = _ioc_cross_price(
                side,
                bid,
                ask,
                spec.sz_decimals,
                collar_bps=eff_unwind_collar_bps,
                ref_px=r_px,
                max_oracle_dev_pct=eff_limits.max_exit_oracle_collar_pct,
            )
            ord_ro = PlannedOrder(
                coin=c,
                side=side,
                limit_px=cross_px,
                sz=sz_rounded,
                notional_usd=round(sz_rounded * cross_px, 2),
                tif="Ioc",
                reduce_only=True,
            )
            if not _reconcile_ioc_passes_stp(ord_ro):
                continue
            resp = adapter.place_ioc_order(ord_ro)
            kind = "unwind_ioc"
        else:
            alo_px = _collared_reduce_only_px(
                side,
                bid,
                ask,
                spec.sz_decimals,
                ref_px=r_px if r_px > 0.0 else None,
                max_collar_pct=eff_limits.max_exit_oracle_collar_pct,
                apply_collar=True,
            )
            ord_ro = PlannedOrder(
                coin=c,
                side=side,
                limit_px=alo_px,
                sz=sz_rounded,
                notional_usd=round(sz_rounded * alo_px, 2),
                tif="Alo",
                reduce_only=True,
            )
            resp = adapter.place_alo_order(ord_ro)
            kind = "unwind_alo"
        actions.append({"action": kind, "order": ord_ro.to_dict(), "response": resp})
        if kind == "unwind_alo":
            unwind_statuses.append(kind)
            if _order_record_succeeded(resp):
                resting_alo_unwind_coins.add(c)
        elif kind == "unwind_ioc":
            did_fill = False
            acct_refreshed = False
            confirmed_sz_ioc = 0.0
            acct_after = fetch_account_fn()
            refreshed_imb, refreshed_eq = _compute_imbalance(acct_after, bbo_snap)
            if abs(refreshed_imb - imbalance_usd) > 1e-6:
                acct = acct_after
                imbalance_usd = refreshed_imb
                perp_eq = refreshed_eq
                did_fill = True
                acct_refreshed = True
            elif _order_record_succeeded(resp):
                confirmed_sz_ioc, has_statuses = _extract_ioc_filled_sz(resp)
                if has_statuses:
                    if confirmed_sz_ioc > 0.0:
                        imbalance_usd += (confirmed_sz_ioc * mid) if side == "buy" else -(confirmed_sz_ioc * mid)
                        did_fill = True
                else:
                    confirmed_sz_ioc = sz_rounded
                    imbalance_usd += (sz_rounded * mid) if side == "buy" else -(sz_rounded * mid)
                    did_fill = True
            if did_fill:
                unwind_statuses.append(kind)
            # When no beta fallback is permitted (e.g. --watchdog-only) and remaining imbalance STILL
            # exceeds tolerance after a 0-fill OR partial-fill IOC unwind, leave a passive oracle-collared
            # reduce-only ALO unwind resting on the residual exposure.
            if not (allow_entry_orders and enable_beta_hedge_fallback) and abs(imbalance_usd) > _eff_max_imbalance(perp_eq):
                if acct_refreshed:
                    cur_sz_rem_signed = float(acct.positions_sz.get(c, 0.0) or 0.0)
                    cur_sz_rem = abs(cur_sz_rem_signed) if (
                        (imbalance_usd > 0.0 and cur_sz_rem_signed > 0.0)
                        or (imbalance_usd < 0.0 and cur_sz_rem_signed < 0.0)
                    ) else 0.0
                else:
                    cur_sz_rem = max(0.0, abs(cur_sz) - confirmed_sz_ioc)
                rem_unwind_usd = min(cur_sz_rem * mid, abs(imbalance_usd))
                rem_sz = min(cur_sz_rem, round_hl_size(rem_unwind_usd / mid, spec.sz_decimals))
                if rem_sz <= 0.0 or rem_sz * mid < eff_limits.min_order_usd:
                    if cur_sz_rem * mid >= eff_limits.min_order_usd:
                        rem_sz = round_hl_size(cur_sz_rem, spec.sz_decimals)
                    else:
                        rem_sz = 0.0
                if rem_sz > 0.0:
                    alo_px = _collared_reduce_only_px(
                        side,
                        bid,
                        ask,
                        spec.sz_decimals,
                        ref_px=r_px if r_px > 0.0 else None,
                        max_collar_pct=eff_limits.max_exit_oracle_collar_pct,
                        apply_collar=True,
                    )
                    ord_fb_alo = PlannedOrder(
                        coin=c,
                        side=side,
                        limit_px=alo_px,
                        sz=rem_sz,
                        notional_usd=round(rem_sz * alo_px, 2),
                        tif="Alo",
                        reduce_only=True,
                    )
                    resp_fb_alo = adapter.place_alo_order(ord_fb_alo)
                    actions.append({"action": "unwind_alo_after_unfilled_ioc", "order": ord_fb_alo.to_dict(), "response": resp_fb_alo})
                    unwind_statuses.append("unwind_alo")
                    if _order_record_succeeded(resp_fb_alo):
                        resting_alo_unwind_coins.add(c)

    failed_fb_coins: set[str] = set()
    allowed_entry_upper = {
        str(x).strip().upper() for x in (eff_limits.allowed_entry_coins or ()) if str(x).strip()
    }
    blocked_entry_upper = {
        str(x).strip().upper() for x in (eff_limits.blocked_coins or ()) if str(x).strip()
    }

    def _next_fallback_order(cur_imbalance: float) -> PlannedOrder | None:
        for fb_coin in residual_hedge_fallback_coins:
            fb_up = str(fb_coin or "").strip().upper()
            if (allowed_entry_upper and fb_up not in allowed_entry_upper) or fb_up in blocked_entry_upper:
                continue
            if fb_coin in foreign or fb_coin in failed_fb_coins or fb_coin not in meta or fb_coin not in bbo_snap:
                continue
            bid, ask, _ = bbo_snap[fb_coin]
            mid = 0.5 * (bid + ask)
            if mid <= 0.0:
                continue
            spread_bps = (ask - bid) / mid * 10_000.0
            if eff_limits.max_entry_spread_bps > 0.0 and spread_bps > eff_limits.max_entry_spread_bps:
                continue
            r_px = float(ref_px.get(fb_coin, 0.0) or 0.0)
            fb_dev_cap = _effective_entry_oracle_dev_cap(fb_coin, eff_limits)
            if fb_dev_cap > 0.0 and r_px > 0.0:
                if abs(mid - r_px) / r_px * 100.0 > fb_dev_cap:
                    continue
            hedge_usd = min(abs(cur_imbalance), float(eff_limits.max_child_usd))
            if hedge_usd < eff_limits.min_order_usd:
                continue
            side = "sell" if cur_imbalance > 0.0 else "buy"
            spec = meta[fb_coin]
            eff_fb_collar_bps = (
                min(float(eff_limits.ioc_chase_slippage_bps), float(eff_limits.max_ioc_slippage_bps))
                if float(eff_limits.max_ioc_slippage_bps) > 0.0
                else float(eff_limits.ioc_chase_slippage_bps)
            )
            cross_px = _ioc_cross_price(
                side,
                bid,
                ask,
                spec.sz_decimals,
                collar_bps=eff_fb_collar_bps,
                ref_px=r_px,
                max_oracle_dev_pct=fb_dev_cap,
            )
            sz_denom = max(mid, cross_px) if side == "buy" else mid
            sz_rounded = round_hl_size(hedge_usd / sz_denom, spec.sz_decimals)
            if sz_rounded <= 0.0 or sz_rounded * cross_px < eff_limits.min_order_usd:
                continue
            return PlannedOrder(
                coin=fb_coin,
                side=side,
                limit_px=cross_px,
                sz=sz_rounded,
                notional_usd=round(sz_rounded * cross_px, 2),
                tif="Ioc",
                reduce_only=False,
            )
        return None

    # 3) Residual Delta Catch-Up Hedge via liquid beta fallback (BTC / ETH) if imbalance still persists.
    if (
        allow_entry_orders
        and enable_beta_hedge_fallback
        and abs(imbalance_usd) > _eff_max_imbalance(perp_eq)
        and _next_fallback_order(imbalance_usd) is not None
    ):
        # Coordinate with any resting reduce-only ALO unwinds from Step 2 before opening a fallback hedge:
        # cancel and confirm cancellation so both cannot neutralize the same exposure.
        cancelled_alo_unwinds = False
        if resting_alo_unwind_coins:
            acct = fetch_account_fn()
            open_unwinds = [
                o
                for o in acct.open_orders
                if str(o.get("coin") or "") not in foreign
                and str(o.get("coin") or "") in resting_alo_unwind_coins
            ]
            if open_unwinds:
                adapter.cancel_all_open_orders(open_unwinds, fast=True)
                cancelled_alo_unwinds = True
                actions.append({"action": "cancel_unwind_alo", "count": len(open_unwinds)})
                acct = fetch_account_fn()
                still_resting = [
                    o
                    for o in acct.open_orders
                    if str(o.get("coin") or "") not in foreign
                    and str(o.get("coin") or "") in resting_alo_unwind_coins
                ]
                imbalance_usd, perp_eq = _compute_imbalance(acct, bbo_snap)
                if still_resting:
                    return {
                        "status": "unwound_alo_cancel_unconfirmed",
                        "imbalance_usd": round(imbalance_usd, 2),
                        "actions": actions,
                    }
            else:
                imbalance_usd, perp_eq = _compute_imbalance(acct, bbo_snap)
            if abs(imbalance_usd) <= _eff_max_imbalance(perp_eq):
                return {"status": "hedged", "imbalance_usd": round(imbalance_usd, 2), "actions": actions}

        fb_succeeded = 0
        for _child_idx in range(max(1, int(max_fallback_children))):
            if abs(imbalance_usd) <= _eff_max_imbalance(perp_eq):
                break
            ord_fb = _next_fallback_order(imbalance_usd)
            if ord_fb is None:
                break
            if not _reconcile_ioc_passes_stp(ord_fb):
                failed_fb_coins.add(ord_fb.coin)
                continue
            resp = adapter.place_ioc_order(ord_fb)
            actions.append({"action": "fallback_hedge_ioc", "order": ord_fb.to_dict(), "response": resp})
            if _order_record_succeeded(resp):
                fb_succeeded += 1
                acct_after = fetch_account_fn()
                refreshed_imb, refreshed_eq = _compute_imbalance(acct_after, bbo_snap)
                if abs(refreshed_imb - imbalance_usd) > 1e-6:
                    acct = acct_after
                    imbalance_usd = refreshed_imb
                    perp_eq = refreshed_eq
                else:
                    confirmed_sz, _ = _extract_ioc_filled_sz(resp)
                    if confirmed_sz > 0.0:
                        fb_bid, fb_ask, _ = bbo_snap[ord_fb.coin]
                        fb_mid = 0.5 * (fb_bid + fb_ask)
                        imbalance_usd += (confirmed_sz * fb_mid) if ord_fb.side == "buy" else -(confirmed_sz * fb_mid)
                        # Snapshot has not caught up with confirmed fill yet -> stop instead of double-hedging.
                        break
                    # Exchange snapshot showed zero fill progress on this coin; try next fallback coin.
                    failed_fb_coins.add(ord_fb.coin)
            else:
                failed_fb_coins.add(ord_fb.coin)

        # If we cancelled resting ALO unwinds and residual imbalance still exceeds tolerance (either all
        # fallback IOCs failed or only a partial fallback succeeded), restore a resized reduce-only ALO unwind.
        restored_alo = False
        if cancelled_alo_unwinds and abs(imbalance_usd) > _eff_max_imbalance(perp_eq):
            for c_restore in sorted(resting_alo_unwind_coins):
                if abs(imbalance_usd) <= _eff_max_imbalance(perp_eq):
                    break
                if c_restore not in meta or c_restore not in bbo_snap:
                    continue
                cur_sz = float(acct.positions_sz.get(c_restore, 0.0) or 0.0)
                if abs(cur_sz) <= 1e-12:
                    continue
                if (imbalance_usd > 0.0 and cur_sz <= 0.0) or (imbalance_usd < 0.0 and cur_sz >= 0.0):
                    continue
                bid, ask, _ = bbo_snap[c_restore]
                mid = 0.5 * (bid + ask)
                if mid <= 0.0:
                    continue
                spec = meta[c_restore]
                unwind_usd = min(abs(cur_sz) * mid, abs(imbalance_usd))
                sz_rounded = min(abs(cur_sz), round_hl_size(unwind_usd / mid, spec.sz_decimals))
                if sz_rounded <= 0.0 or sz_rounded * mid < eff_limits.min_order_usd:
                    continue
                side = "sell" if cur_sz > 0 else "buy"
                r_px = float(ref_px.get(c_restore, 0.0) or 0.0)
                alo_px = _collared_reduce_only_px(
                    side,
                    bid,
                    ask,
                    spec.sz_decimals,
                    ref_px=r_px if r_px > 0.0 else None,
                    max_collar_pct=eff_limits.max_exit_oracle_collar_pct,
                    apply_collar=True,
                )
                ord_restore = PlannedOrder(
                    coin=c_restore,
                    side=side,
                    limit_px=alo_px,
                    sz=sz_rounded,
                    notional_usd=round(sz_rounded * alo_px, 2),
                    tif="Alo",
                    reduce_only=True,
                )
                resp_restore = adapter.place_alo_order(ord_restore)
                actions.append({"action": "restore_unwind_alo", "order": ord_restore.to_dict(), "response": resp_restore})
                if _order_record_succeeded(resp_restore):
                    restored_alo = True

        if fb_succeeded > 0:
            fb_status = (
                "hedged_fallback_ioc"
                if abs(imbalance_usd) <= _eff_max_imbalance(perp_eq)
                else "partial_fallback_ioc"
            )
            return {"status": fb_status, "imbalance_usd": round(imbalance_usd, 2), "actions": actions}

        if cancelled_alo_unwinds and not restored_alo:
            return {"status": "unwind_alo_restore_failed", "imbalance_usd": round(imbalance_usd, 2), "actions": actions}

    final_status = (
        "unwound_alo"
        if ("unwind_alo" in unwind_statuses and abs(imbalance_usd) > _eff_max_imbalance(perp_eq))
        else (
            "unwound_ioc"
            if "unwind_ioc" in unwind_statuses
            else ("unwound_alo" if "unwind_alo" in unwind_statuses else "no_action")
        )
    )
    return {"status": final_status, "imbalance_usd": round(imbalance_usd, 2), "actions": actions}
