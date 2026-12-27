"""Pure Hyperliquid risk models, violation classification, kill-switch, and pre-trade filters.

Zero I/O, network, SQLite, or outer-layer imports: all functions operate purely on
in-memory snapshots, risk limits, quotes, and target-weight dictionaries.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import logging
import math
import time
from typing import Any, Iterable, Sequence

_logger = logging.getLogger(__name__)

BookTop = tuple[float | None, float | None, int]
BookDepthUSD = tuple[float, float]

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
TOP15_LIQUID_TESTNET_WHITELIST: tuple[str, ...] = (
    "BTC",
    "ETH",
    "SOL",
    "HYPE",
    "XRP",
    "DOGE",
    "SUI",
    "LINK",
    "AVAX",
    "BNB",
    "AAVE",
    "TAO",
    "ADA",
    "ARB",
    "UNI",
)
DEFAULT_TESTNET_MAX_ENTRY_SPREAD_BPS = 15.0
DEFAULT_TESTNET_MIN_TOP5_DEPTH_USD = 5_000.0
DEFAULT_MIN_PERPS_EQUITY_USD = 50.0
DEFAULT_SPOT_USDC_BUFFER_USD = 10.0


@dataclass(frozen=True, slots=True)
class AssetSpec:
    coin: str
    sz_decimals: int
    max_leverage: int
    only_isolated: bool = False
    margin_mode: str = "normal"
    growth_mode: bool = False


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


def classify_violations(violations: list[str]) -> tuple[bool, bool, bool]:
    """Return ``(data_integrity, account_risk, drawdown)`` flags for kill-switch reasons."""
    data_integrity = any(v.startswith(DATA_INTEGRITY_VIOLATIONS) for v in violations)
    account_risk = any(v.startswith(ACCOUNT_RISK_VIOLATIONS) for v in violations)
    drawdown = any(v.startswith(FLATTEN_VIOLATIONS) for v in violations)
    return data_integrity, account_risk, drawdown


def compute_risk_config_hash(limits: RiskLimits, *, require_agent_wallet: bool = False) -> str:
    """Canonical SHA-256 prefix of risk limits for audit-trail timelock/tamper visibility."""
    payload = {**asdict(limits), "require_agent_wallet": bool(require_agent_wallet)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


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
    recent_fills: list[dict[str, Any]] | None = None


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
    spot_total = (
        max(0.0, float(account.spot_usdc_usd or 0.0)) if math.isfinite(float(account.spot_usdc_usd or 0.0)) else 0.0
    )
    spot_hold = (
        max(0.0, float(account.spot_usdc_hold_usd or 0.0))
        if math.isfinite(float(account.spot_usdc_hold_usd or 0.0))
        else 0.0
    )
    avail_spot = max(0.0, spot_total - spot_hold)
    min_req = (
        max(0.0, float(min_perps_equity_usd)) if math.isfinite(min_perps_equity_usd) else DEFAULT_MIN_PERPS_EQUITY_USD
    )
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


# --------------------------------------------------------------------------- Drawdown & kill-switch gates


def parse_drawdown_pct_or_halt(raw_dd: object) -> tuple[float, dict[str, str] | None]:
    """Parse ``drawdown_pct`` strictly; return a ``corrupt_drawdown_pct`` halt reason if non-finite."""
    if raw_dd is None:
        return 0.0, None
    try:
        dd_val = float(raw_dd)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        dd_val = float("nan")
    if not math.isfinite(dd_val):
        return 0.0, {"source": "testnet_risk", "code": "corrupt_drawdown_pct", "detail": f"drawdown_pct={raw_dd!r}"}
    return dd_val, None


def merge_halt_reasons(prev_reasons: object, new_reasons: list[dict[str, str]]) -> list[dict[str, str]]:
    """Preserve prior latched halt reasons while appending any new distinct ``(source, code)`` entries."""
    if not isinstance(prev_reasons, list) or not prev_reasons:
        return new_reasons
    merged: list[dict[str, str]] = []
    seen_keys: set[tuple[str, str]] = set()
    for item in [*prev_reasons, *new_reasons]:
        if not isinstance(item, dict):
            continue
        key = (str(item.get("source") or ""), str(item.get("code") or ""))
        if key not in seen_keys:
            seen_keys.add(key)
            merged.append(item)
    return merged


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


def unit_nav_capital_base(
    stored_base_usd: float,
    prev_net_flow_usd: float | None,
    cur_net_flow_usd: float | None,
    *,
    pre_flow_equity_usd: float | None = None,
    current_equity_usd: float | None = None,
) -> float:
    """Move the capital-floor base across external flows like fund units (unit-NAV accounting).

    A deposit or withdrawal of ``delta`` buys or redeems units at the NAV just before it, so the
    base scales by ``(E_pre + delta) / E_pre``: moving capital in or out leaves the cumulative
    loss percentage unchanged. Subtracting a withdrawal dollar-for-dollar would instead divide the
    same dollar loss by a smaller base and inflate it (a 6.2% loss read 12.5% after withdrawing
    half the account), and adding a deposit while underwater would dilute a real loss.

    ``E_pre`` is ``pre_flow_equity_usd`` (equity observed before the flow) or, when unknown,
    ``current_equity_usd - delta``. Without a usable ``E_pre`` the base moves by ``delta``.
    """
    if not (math.isfinite(stored_base_usd) and stored_base_usd > 0):
        return stored_base_usd
    if prev_net_flow_usd is None or cur_net_flow_usd is None:
        return stored_base_usd
    delta = cur_net_flow_usd - prev_net_flow_usd
    if not math.isfinite(delta) or abs(delta) <= 1e-9:
        return stored_base_usd
    pre_eq: float | None = None
    if pre_flow_equity_usd is not None and math.isfinite(pre_flow_equity_usd) and pre_flow_equity_usd > 0:
        pre_eq = float(pre_flow_equity_usd)
    elif current_equity_usd is not None and math.isfinite(current_equity_usd) and current_equity_usd - delta > 0:
        pre_eq = float(current_equity_usd) - delta
    if pre_eq is not None and pre_eq + delta > 0:
        return stored_base_usd * (pre_eq + delta) / pre_eq
    return max(0.0, stored_base_usd + delta)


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
    capital_floor_base_usd: float | None = None,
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
        floor_base = capital_floor_base_usd if capital_floor_base_usd is not None else capital_base_usd
        cap_loss = capital_loss_pct(eff_dd_eq, floor_base)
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


def stale_exit_quotes(
    account: AccountSnapshot,
    target_weights: dict[str, float],
    bbo: dict[str, tuple[float, float, int]],
    limits: RiskLimits,
    *,
    now_ms: int,
) -> set[str]:
    """Held coins with no target whose quote is older than ``max_stale_feed_sec``.

    ``check_kill_switch`` looks at the quotes of the targets only, and one old book must not stop the other closes.
    """
    if limits.max_stale_feed_sec <= 0.0:
        return set()
    return {
        c
        for c, sz in account.positions_sz.items()
        if abs(float(sz or 0.0)) > 1e-12
        and c in bbo
        and abs(float(target_weights.get(c, 0.0) or 0.0)) <= 1e-9
        and (now_ms - bbo[c][2]) / 1000.0 > limits.max_stale_feed_sec
    }


def evaluate_coin_stop_losses(
    account: AccountSnapshot,
    limits: RiskLimits,
    reference_px: dict[str, float] | None = None,
    bbo: dict[str, tuple[float, float, int]] | None = None,
    *,
    active_cooldowns: dict[str, int] | None = None,
    foreign_coins: set[str] | None = None,
) -> tuple[list[str], set[str]]:
    """Pure evaluation of per-coin unrealized-loss stop-losses combined with pre-loaded cooldowns.

    Returns ``(coin_stop_loss_triggered, sl_active_coins)`` with zero filesystem I/O.
    """
    foreign = {str(c) for c in (foreign_coins or ()) if c}
    cooldown_keys = set((active_cooldowns or {}).keys())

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
                upnl = (
                    szi_f * (rpx - epx)
                    if (math.isfinite(epx) and math.isfinite(rpx) and epx > 0.0 and rpx > 0.0)
                    else 0.0
                )
            if not math.isfinite(upnl) or upnl <= -loss_limit_usd:
                coin_stop_loss_triggered.append(c_pos)
    coin_stop_loss_triggered.sort()
    sl_active_coins = (set(coin_stop_loss_triggered) | cooldown_keys) - foreign
    return coin_stop_loss_triggered, sl_active_coins


# --------------------------------------------------------------------------- Funding settlement timing gates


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


# --------------------------------------------------------------------------- Universe parity & liquidity filters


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
    bbo: dict[str, tuple[float, float, int]],
    reference_px: dict[str, float] | None,
    limits: RiskLimits,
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
        if not (
            math.isfinite(bid)
            and math.isfinite(ask)
            and bid > 0.0
            and ask >= bid
            and math.isfinite(mid)
            and mid > 0.0
        ):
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
        if (
            max_gross >= 0
            and sum(abs(w) for w in centered.values()) > max_gross
            and sum(abs(w) for w in centered.values()) > 1e-9
        ):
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
