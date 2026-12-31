"""Paper fund limits applied to both proposed and executable allocations."""

from __future__ import annotations

from collections.abc import Collection, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pandas as pd

from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.reserve_guard import CASH, reserve_guard
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.state_io import read_state
from hl_quant.domain.strategy_registry import strategy_ids_by_engine, telemetry_sleeve_folders, xsec_engine_ids
from hl_quant.common.num import as_float, as_int
from hl_quant.common.parquet import first_tick_ms
from hl_quant.hl_portfolio_netting import extract_sleeve_exposures_per_usd, measured_sleeves, risk_underlying
from hl_quant.common.v6_books import book_path
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.portfolio.coin_risk import CoinRisk, cap_usage, coin_cap, load_coin_risk
from hl_quant.portfolio.issuer_peg import ISSUER_PRICE_FILE, IssuerPegs, held_issuers
from hl_quant.portfolio.shadow_sleeve_exposures import SHADOW_ORTHOGONAL_SLEEVE_FOLDERS

DAY_MS = 86_400_000
WATCH_PRICE_TTL_MS = 300_000
RESERVE = "tier0_lending_reserve"
# Portfolio V1, approved by the fund owner on 2026-12-17 for a market-neutral fund with steady income
# (the live fund's weights are written in config/portfolios/autopilot.yaml; this copy is the ``v1`` preset
# of portfolio files and the list of XS baskets the fund admits):
# 60% reserve, 20% CEX x DEX, 5% Micro-Alpha and 15% across three XS baskets. Every other sleeve,
# Crisis-CTA, HIP-3 and Stat-Arb included, gets 0.
# The reserve splits 45% yield stack / 15% Tier-0: Tier-0 sits at its 15% look-through floor and
# max_tier0_reserve_weight, 5 points above min_tier0_reserve_weight so ordinary drift does not trip the
# reserve-floor breach, and the stack keeps 5 points below its 50% cap (three issuers at 15% each).
V1_TARGETS = (
    ("hyperevm_yield_stack", 0.45),
    (RESERVE, 0.15),
    ("cex_dex_paper", 0.20),
    ("micro_alpha_paper", 0.05),
    ("xs_funding_shock_paper", 0.04),
    ("xs_funding_vr_paper", 0.07),
    ("xs_clv_pressure_paper", 0.04),
)
# The fund admits the XS baskets of V1 (CLV joined with V1) plus promoted_alpha_pool_paper
# (governed by xs_cap <= 0.30 and cut in defensive mode). Newly registered XS sleeves start in research.
XS = tuple(
    dict.fromkeys([*(key for key, _ in V1_TARGETS if key in xsec_engine_ids()), "promoted_alpha_pool_paper"])
)
QUARANTINE = (
    (frozenset(xsec_engine_ids()) - set(XS))
    | frozenset(strategy_ids_by_engine("pairs", "mm"))
    | {
        "mm_as_sleeve",
        "mm_paper_queue",
        "mm_paper",
        "metamodel_paper",
    }
)
RISK_ON = (*XS, *strategy_ids_by_engine("event", "listing"))
MODES = ("normal", "freeze", "defensive")
FREEZE_LOSS = 0.001
DEFENSIVE_LOSS = 0.002
DEFENSIVE_DRAWDOWN = 0.005
# Largest rise of NAV in one tick that counts as a new peak at once. The largest in a month of the 41 journals of
# production was 0.28%, so a real fall is measured from the same peak as before.
PEAK_STEP = 0.005
# Safety ceilings on the limits of every portfolio file (config/portfolios/*.yaml), the live fund's
# included. They sit at profile F, the largest risk budget the fund owner approved (2026-12-16). A file
# above any of them is rejected (PortfolioConfigError) and the fund does not tick on it: raising a ceiling
# is a reviewed code change, never a config edit. A limit of 0 is the tightest setting, except
# net_delta_cap and coin_risk_cap, where 0 disables the limit and the live fund must keep it on.
SAFETY_CEILINGS = MappingProxyType(
    {
        "xs_cap": 0.55,
        "cta_cap": 0.10,
        "coin_cap": 0.035,
        "coin_risk_cap": 0.0025,
        "net_delta_cap": 0.03,
        "freeze_loss": 4 * FREEZE_LOSS,
        "defensive_loss": 4 * DEFENSIVE_LOSS,
        "defensive_drawdown": 5 * DEFENSIVE_DRAWDOWN,
        "sleeve_dd_scale": 3.0,
        "portable_alpha_overlay_cap": 0.25,
    }
)
# Most NAV one active sleeve may be given by a portfolio file (fixed target, core weight or the
# allocator's per-sleeve cap). The Tier-0 reserve and the yield stack keep their own limits.
MAX_ACTIVE_SLEEVE_WEIGHT = 0.40


# Lending, vaults and cash: no paper book behind them and no coin legs.
_RESERVES = frozenset({RESERVE, "hyperevm_yield_stack", "hlp_savings_reserve", CASH})
# Books whose coin legs the limits know. Boros swaps a floating funding rate for a fixed one and holds no coin.
MEASURED = measured_sleeves() | {"boros_paper"}

# Leave a buffer below coin/net-delta/XS caps (default 1%; live V5 opts into 5% via coin_cap_headroom=0.95).


@dataclass(frozen=True)
class PaperRiskPolicy:
    xs_cap: float = 0.15
    cta_cap: float = 0.05
    coin_cap: float = 0.01
    # Fund loss budget: intraday loss that freezes growth, intraday loss or drawdown from the
    # peak that turns the fund defensive. They scale with the exposure the caps allow.
    freeze_loss: float = FREEZE_LOSS
    defensive_loss: float = DEFENSIVE_LOSS
    defensive_drawdown: float = DEFENSIVE_DRAWDOWN
    # Multiplies the per-sleeve drawdown brake (halve at warn, zero at stop).
    sleeve_dd_scale: float = 1.0
    # By default the policy can only tighten the allocator's own CTA and XS-cluster limits.
    # A policy that raises the risk budget sets them to its caps instead.
    override_config_caps: bool = False
    # Limit on the signed net delta of the whole book (sum of per-coin net deltas, NAV share).
    # 0 disables it. The per-coin cap alone lets many small same-sign legs add up to a market bet.
    net_delta_cap: float = 0.0
    # Crisis-CTA whose live track and forward estimate both trail Tier-0 keeps at most the
    # below-reserve cap of the carry sleeves (#265), until either recovers above the reserve.
    cta_below_reserve_exit: bool = False
    # Optional bounded Portable Alpha overlay cap on top of yield-bearing collateral (0 disables).
    portable_alpha_overlay_cap: float = 0.0
    # Fraction of coin_cap / net_delta_cap / xs_cap that a trim targets (0.99 default; 0.95 leaves 5% buffer).
    coin_cap_headroom: float = 0.99
    # Limit on one coin's net delta times its daily volatility (NAV share). It tightens ``coin_cap`` for
    # volatile coins, never loosens it. 0 disables it.
    coin_risk_cap: float = 0.0

    def quarantined_sleeves(self) -> frozenset[str]:
        """Sleeves blocked by this risk policy (primary keeps full QUARANTINE)."""
        return QUARANTINE

    def needs_coin_risk(self) -> bool:
        """The policy reads the price history of the coins held by the XS baskets."""
        return self.coin_risk_cap > 0.0

    def freeze_swap_sleeves(self) -> frozenset[str]:
        """Hedged carry sleeves that may take over capital a frozen fund pulls out of riskier ones."""
        return frozenset()

    def loss_allowance(self, budget: dict[str, Any]) -> float | None:
        """Full size of the limit :func:`next_loss_buffer` measures to: the day's loss or the drawdown from the peak."""
        if budget["mode"] == "defensive":
            return None
        opening, peak = budget["opening_net_usd"], budget["peak_net_usd"]
        daily = opening * (self.freeze_loss if budget["mode"] == "normal" else self.defensive_loss)
        drawdown = peak * self.defensive_drawdown
        return round(daily if opening - daily >= peak - drawdown else drawdown, 4)

    def epoch_fields(self) -> dict[str, Any]:
        """Policy fields that identify the fund's config epoch (unset opt-ins stay out)."""
        out = dict(vars(self))
        if abs(float(self.coin_cap_headroom) - 0.99) <= 1e-9:
            out.pop("coin_cap_headroom", None)
        if self.coin_risk_cap <= 0.0:
            out.pop("coin_risk_cap", None)
        return out

    def configure(self, cfg: AutopilotConfig) -> AutopilotConfig:
        override = self.override_config_caps
        pa_cap = max(0.0, float(self.portable_alpha_overlay_cap))
        pa_enabled = pa_cap > 0.0
        return replace(
            cfg,
            max_directional_weight=self.cta_cap if override else min(cfg.max_directional_weight, self.cta_cap),
            min_crisis_cta_floor_weight=min(cfg.min_crisis_cta_floor_weight, self.cta_cap),
            min_stat_arb_weight=0.0,
            stat_arb_pre_gate_cap_weight=0.0,
            stat_arb_post_gate_target_weight=0.0,
            stat_arb_post_gate_cap_weight=0.0,
            min_xs_funding_shock_weight=0.0,
            min_xs_funding_vr_weight=0.0,
            max_xs_cluster_weight=self.xs_cap if override else min(cfg.max_xs_cluster_weight or self.xs_cap, self.xs_cap),
            sleeve_dd_warn_pct=cfg.sleeve_dd_warn_pct * self.sleeve_dd_scale,
            sleeve_dd_stop_pct=cfg.sleeve_dd_stop_pct * self.sleeve_dd_scale,
            # An overlay stays disabled unless the portfolio policy explicitly grants a bounded cap.
            enable_portable_alpha_overlay=pa_enabled,
            max_portable_alpha_overlay_weight=(
                (pa_cap if override else min(cfg.max_portable_alpha_overlay_weight, pa_cap)) if pa_enabled else 0.0
            ),
            portable_alpha_rebal_deadband_pct=cfg.portable_alpha_rebal_deadband_pct if pa_enabled else 0.0,
        )


# Profile F: twice the risk budget of profile B, approved by the fund owner on 2026-12-16.
# Every limit that binds the market-neutral book doubles together: per-coin delta, XS cluster,
# Crisis-CTA, the fund loss budget and the sleeve drawdown brake. Doubling the caps alone would be
# undone by the unchanged loss budget, which then turns the fund defensive about every third day.
DOUBLE_RISK = PaperRiskPolicy(
    xs_cap=0.30,
    cta_cap=0.10,
    coin_cap=0.02,
    freeze_loss=2 * FREEZE_LOSS,
    defensive_loss=2 * DEFENSIVE_LOSS,
    defensive_drawdown=2 * DEFENSIVE_DRAWDOWN,
    sleeve_dd_scale=2.0,
    override_config_caps=True,
)
# Profile N: the market-neutral fund. F's limits on the neutral book (XS cluster, per-coin delta, loss
# budget, drawdown brake) stay; the directional risk goes. After the switch to F, Crisis-CTA at 10% NAV
# lost $508 in a day and held about -4.6% NAV net short, nearly all of the fund's net exposure.
# N keeps Crisis-CTA at most 2% NAV (1% while it trails Tier-0) and the whole book within 2% NAV net delta.
NEUTRAL = replace(DOUBLE_RISK, cta_cap=0.02, net_delta_cap=0.02, cta_below_reserve_exit=True)


@dataclass(frozen=True)
class FixedTargetPolicy(PaperRiskPolicy):
    """A risk profile with a fixed portfolio instead of the allocator's model weights.

    Every sleeve not listed gets 0. A listed sleeve is capped at exactly its target, so the
    allocator's readiness, young-sleeve, below-reserve, go-live, unproven Micro-Alpha and CUSUM caps
    no longer change it; the sleeve drawdown brake still halves it at warn and zeroes it at stop.
    The policy's own limits (CTA, XS cluster, per-coin and net delta, loss budget) bind as before,
    and every cut goes to Tier-0.
    """

    targets: tuple[tuple[str, float], ...] = ()
    name: str = "fixed"

    def target_map(self) -> dict[str, float]:
        return {key: float(weight) for key, weight in self.targets}

    def configure(self, cfg: AutopilotConfig) -> AutopilotConfig:
        cfg = super().configure(cfg)
        targets = self.target_map()
        return replace(
            cfg,
            # The yield stack keeps its own health and issuer caps; Tier-0 takes the remainder.
            fixed_sleeve_caps=tuple(
                (key, weight) for key, weight in self.targets if key not in (RESERVE, "hyperevm_yield_stack")
            ),
            max_yield_stack_weight=min(cfg.max_yield_stack_weight, targets.get("hyperevm_yield_stack", 0.0)),
            min_tier0_reserve_weight=min(cfg.min_tier0_reserve_weight, targets.get(RESERVE, cfg.min_tier0_reserve_weight)),
            min_lookthrough_tier0_weight=min(
                cfg.min_lookthrough_tier0_weight, targets.get(RESERVE, cfg.min_lookthrough_tier0_weight)
            ),
            min_rebalance_interval_hours=(
                min(cfg.min_rebalance_interval_hours, 2.0)
                if self.portable_alpha_overlay_cap > 0.0
                else cfg.min_rebalance_interval_hours
            ),
            max_rebalance_step_weight=(
                max(cfg.max_rebalance_step_weight, 0.20)
                if self.portable_alpha_overlay_cap > 0.0
                else cfg.max_rebalance_step_weight
            ),
            # The fixed weights are the decision: go straight to them instead of blending the old model
            # targets in, and do not hold a move back because the model expects little carry from it.
            target_weight_ewma_alpha=1.0,
            max_rebalance_payback_days=0.0,
            min_rebalance_gain_to_cost_ratio=0.0,
        )

    def allocate(
        self,
        sleeves: dict[str, dict[str, Any]],
        base: dict[str, float],
        *,
        tier0_apr_pct: float,
        min_tier0_weight: float = 0.0,
    ) -> tuple[dict[str, float], dict[str, Any]]:
        targets = self.target_map()
        out = {key: 0.0 for key in base}
        skipped: list[str] = []
        for key, weight in targets.items():
            if key in (RESERVE, "hyperevm_yield_stack") or (sleeves.get(key) or {}).get("active"):
                out[key] = weight
            else:
                # A sleeve with no live book cannot take capital; its share waits in Tier-0.
                out[key] = 0.0
                skipped.append(key)
        out[RESERVE] = max(0.0, 1.0 - sum(v for k, v in out.items() if k != RESERVE))
        record = {
            "allocator": self.name,
            "targets": {key: round(weight, 6) for key, weight in sorted(targets.items())},
            "inactive_to_tier0": sorted(skipped),
        }
        return out, record



def opening_budget(
    directory: Path, now_ms: int, previous_net: float, policy: PaperRiskPolicy | None = None
) -> dict[str, Any]:
    """Seed a mid-day upgrade from the last accepted close, not the deployment price."""
    ticks = directory / "ticks.parquet"
    if not ticks.is_file():
        return {}
    try:
        rows = pd.read_parquet(ticks, columns=["tick_ms", "net_equity_usd"])
    except (OSError, ValueError, KeyError):
        return {}
    rows = rows.loc[(rows["tick_ms"] < now_ms) & (rows["net_equity_usd"] > 0)].sort_values("tick_ms")
    start = (now_ms // DAY_MS) * DAY_MS
    before = rows.loc[rows["tick_ms"] < start]
    today = rows.loc[rows["tick_ms"] >= start]
    if today.empty:
        return {}
    base = as_float(before.net_equity_usd.iloc[-1] if not before.empty else today.net_equity_usd.iloc[0], previous_net)
    budget: dict[str, Any] = {}
    for tick_ms, net in today[["tick_ms", "net_equity_usd"]].itertuples(index=False, name=None):
        budget = loss_budget(budget, now_ms=int(tick_ms), prev_net=base, marked_net=float(net), policy=policy)
        base = float(net)
    return budget


def loss_budget(
    previous: dict[str, Any],
    *,
    now_ms: int,
    prev_net: float,
    marked_net: float,
    policy: PaperRiskPolicy | None = None,
    accepted: bool = True,
) -> dict[str, Any]:
    """Latch breaches through UTC midnight, including across retries and worker restarts.

    Nothing ever lowers the peak, so one false price in it would keep the fund defensive for good. A fall tightens the
    mode at once whatever it was read from, but only the NAV of a tick raises the peak: an ordinary rise right away, a
    jump above ``PEAK_STEP`` once a second tick has held it. ``accepted=False`` marks the minute watch's estimate,
    which no NAV guard has checked: it never does.
    """
    limits = policy or PaperRiskPolicy()
    day = now_ms // DAY_MS
    same_day = as_int(previous.get("day_utc"), -1) == day
    opening = as_float(previous.get("opening_net_usd"), prev_net) if same_day else prev_net
    opening = max(1.0, opening)
    peak = as_float(previous.get("peak_net_usd")) or prev_net
    if accepted:
        peak = max(peak, min(prev_net, marked_net))
        if marked_net <= peak * (1.0 + min(PEAK_STEP, limits.defensive_drawdown / 2.0)):
            peak = max(peak, marked_net)
    intraday = (opening - marked_net) / opening
    drawdown = max(0.0, peak - marked_net) / max(peak, 1.0)
    level = (
        2
        if intraday >= limits.defensive_loss or drawdown >= limits.defensive_drawdown
        else int(intraday >= limits.freeze_loss)
    )
    if same_day and previous.get("mode") in MODES:
        level = max(level, MODES.index(previous["mode"]))
    return {
        "day_utc": day,
        "opening_net_usd": opening,
        "peak_net_usd": peak,
        "daily_pnl_usd": round(marked_net - opening, 4),
        "drawdown_pct": round(drawdown * 100, 5),
        "mode": MODES[level],
    }


def next_loss_buffer(
    budget: dict[str, Any], estimate: float, policy: PaperRiskPolicy | None = None
) -> float | None:
    """Distance to the first applicable loss limit, including the peak drawdown guard."""
    if budget["mode"] == "defensive":
        return None
    limits = policy or PaperRiskPolicy()
    daily_limit = limits.freeze_loss if budget["mode"] == "normal" else limits.defensive_loss
    floor = max(
        budget["opening_net_usd"] * (1 - daily_limit),
        budget["peak_net_usd"] * (1 - limits.defensive_drawdown),
    )
    return round(max(0.0, estimate - floor), 4)


def held_cta_symbols(state: dict[str, Any]) -> dict[str, float]:
    positions = (state.get("cta_state") or {}).get("positions_qty") or {}
    return {coin: qty for coin, value in positions.items() if (qty := as_float(value))}


def coin_weights(weights: dict[str, float], exposures: dict[str, dict[str, float]]) -> dict[str, float]:
    result: dict[str, float] = {}
    for sleeve, legs in exposures.items():
        for coin, leg in legs.items():
            result[coin] = result.get(coin, 0.0) + weights.get(sleeve, 0.0) * leg
    return result


def started_again(base: float, capital: float, *, first_ms: int, fund_ms: int) -> bool:
    """True when the book's first tick is newer than the fund's last one, so ``base`` is the equity of the book before.

    A base equal to the starting capital is this book's own: it is only on its first tick.
    """
    return 0 < fund_ms < first_ms and abs(base - capital) > 0.01


def hold_frozen(weights: dict[str, float], held: dict[str, float], frozen: Collection[str]) -> dict[str, float]:
    """``weights`` with every frozen book at what the fund holds in it: a book without a checkpoint cannot be traded.

    An allocator that does not see the book has given its share to the others, so their purchases are cut by it first
    and the reserve pays the rest. Sales of the others stand.
    """
    if not frozen:
        return weights
    out = {**weights, **{key: held.get(key, 0.0) for key in frozen}}
    kept = sum(out[key] - weights.get(key, 0.0) for key in frozen)
    buys = {k: w - held.get(k, 0.0) for k, w in out.items() if k not in (*frozen, RESERVE, CASH) and w > held.get(k, 0.0)}
    cut = min(1.0, max(0.0, kept) / total) if (total := sum(buys.values())) > 0.0 else 0.0
    for key, bought in buys.items():
        out[key] -= bought * cut
    out[RESERVE] = max(0.0, 1.0 - sum(w for k, w in out.items() if k != RESERVE))
    return out


@dataclass(frozen=True)
class AllocationBudget:
    policy: PaperRiskPolicy
    exposures: dict[str, dict[str, float]]
    mode: str
    nav_ratio: float
    reserve_blocked: bool = False
    coin_risk: CoinRisk = field(default_factory=CoinRisk)
    # Sleeves with a record this tick; ``None`` when the caller only checks what is held.
    books: frozenset[str] | None = None
    # Held books without a usable checkpoint: they keep their weight whatever the limits say.
    frozen: frozenset[str] = frozenset()

    @classmethod
    def from_book(
        cls,
        policy: PaperRiskPolicy,
        root: Path,
        cta: dict[str, Any],
        mode: str,
        nav_ratio: float,
        xs_exposures: dict[str, dict[str, float]] | None = None,
        *,
        reserve_blocked: bool = False,
        now_ms: int,
        books: Iterable[str] | None = None,
        frozen: Collection[str] = (),
    ) -> AllocationBudget:
        exposures, _ = extract_sleeve_exposures_per_usd(root, cta_state=cta, include_hedges=True)
        exposures.update(xs_exposures or {})
        exposures = {key: legs for key, legs in exposures.items() if key not in frozen}
        risk = load_coin_risk(root, now_ms) if policy.coin_risk_cap > 0.0 else CoinRisk()
        ticked = None if books is None else frozenset(books)
        return cls(policy, exposures, mode, min(1.0, max(0.0, nav_ratio)), reserve_blocked, risk, ticked, frozenset(frozen))

    def unmeasured(self, sleeves: Iterable[str]) -> list[str]:
        """Those of ``sleeves`` whose coins nobody can count: no reader for their legs, or no book at all.

        Read as a flat book, such a sleeve would pass every coin and net delta limit at any size.
        """
        closed = self.policy.quarantined_sleeves() | _RESERVES | self.frozen
        return sorted(
            name for name in set(sleeves) - closed
            if name not in MEASURED or (self.books is not None and name not in self.books)
        )

    def cap_for(self, coin: str) -> float:
        """Largest net delta one coin may have now, as a share of gross equity."""
        return coin_cap(self.coin_risk.daily_vol(coin), self.policy.coin_cap, self.policy.coin_risk_cap) * self.nav_ratio

    def limit(self, proposed: dict[str, float], held: dict[str, float]) -> dict[str, float]:
        unknown = {key: min(proposed[key], held.get(key, 0.0)) for key in self.unmeasured(proposed)}
        proposed = hold_frozen({**proposed, **unknown}, held, self.frozen)
        w = dict(proposed)
        w.pop(CASH, None)
        if self.reserve_blocked and "hyperevm_yield_stack" in w:
            w["hyperevm_yield_stack"] = min(w["hyperevm_yield_stack"], held.get("hyperevm_yield_stack", 0.0))
        for key in w:
            if key in self.frozen:
                continue
            if key in self.policy.quarantined_sleeves() or (self.mode == "defensive" and key in RISK_ON):
                w[key] = 0.0
            elif self.mode != "normal" and key != RESERVE:
                w[key] = min(w[key], held.get(key, 0.0))
        if self.mode == "freeze":
            self._swap_into_carry(w, proposed, held)
        if w.get("crisis_cta", 0.0) > self.policy.cta_cap:
            w["crisis_cta"] = 0.99 * self.policy.cta_cap
        total_xs = sum(w.get(key, 0.0) for key in XS)
        if total_xs > self.policy.xs_cap:
            for key in XS:
                if key in w:
                    w[key] *= self.policy.coin_cap_headroom * self.policy.xs_cap / total_xs

        # Scale whole baskets. Never trade one leg of a hedge to meet a portfolio cap.
        # Rechecking after each cut also catches an offset removed on another coin or a cut that
        # moved the book's net delta.
        net_cap = self.policy.net_delta_cap * self.nav_ratio
        for _ in range(8):
            coin_ok = self._limit_worst_coin(w)
            net_ok = self._limit_net_delta(w, net_cap)
            if coin_ok and net_ok:
                break
        else:
            # Overlapping baskets can converge slowly. One common factor is exact for both limits.
            delta = coin_weights(w, self.exposures)
            ratio = max((cap_usage(d, self.cap_for(coin)) for coin, d in delta.items()), default=0.0)
            if self.policy.net_delta_cap > 0:
                net = abs(sum(delta.values()))
                ratio = max(ratio, net / net_cap if net_cap > 0 else (float("inf") if net > 0 else 0.0))
            if ratio > 1.0:
                headroom = max(0.5, min(1.0, float(self.policy.coin_cap_headroom)))
                for key in self.exposures.keys() & w.keys():
                    w[key] *= headroom / ratio
        w[RESERVE] = max(0.0, 1.0 - sum(v for k, v in w.items() if k != RESERVE))
        if self.reserve_blocked:
            # A defensive sale must not become a new loan in an impaired reserve.
            invested = min(w[RESERVE], held.get(RESERVE, 0.0))
            w[CASH] = w[RESERVE] - invested
            w[RESERVE] = invested
        elif CASH in proposed or CASH in held:
            w[CASH] = 0.0
        return w

    def _swap_into_carry(self, w: dict[str, float], proposed: dict[str, float], held: dict[str, float]) -> None:
        """While frozen, give hedged carry only what this same rotation takes out of directional sleeves.

        Total weight at risk never grows, and nothing moves out of the reserve.
        """
        want = {
            key: proposed[key] - w[key]
            for key in sorted(self.policy.freeze_swap_sleeves() & w.keys())
            if proposed[key] > w[key] and key not in self.policy.quarantined_sleeves()
        }
        freed = sum(max(0.0, held.get(key, 0.0) - w.get(key, 0.0)) for key in (*RISK_ON, "crisis_cta"))
        total = sum(want.values())
        if total <= 1e-9 or freed <= 1e-9:
            return
        for key, extra in want.items():
            w[key] += extra * min(1.0, freed / total)

    def _limit_worst_coin(self, w: dict[str, float]) -> bool:
        """Cut every basket on the coin furthest over its own cap. True when nothing was over."""
        delta = coin_weights(w, self.exposures)
        worst = max(delta, key=lambda c: cap_usage(delta[c], self.cap_for(c)), default="")
        cap = self.cap_for(worst)
        if abs(delta.get(worst, 0.0)) <= cap + 1e-10:
            return True
        headroom = max(0.5, min(1.0, float(self.policy.coin_cap_headroom)))
        factor = headroom * cap / abs(delta[worst])
        for key, legs in self.exposures.items():
            if key in w and legs.get(worst):
                w[key] *= factor
        return False

    def _limit_net_delta(self, w: dict[str, float], cap: float) -> bool:
        """Cut the sleeves that add to the book's net delta, never the ones that offset it."""
        if self.policy.net_delta_cap <= 0.0:
            return True
        net = sum(coin_weights(w, self.exposures).values())
        if abs(net) <= cap + 1e-10:
            return True
        sign = 1.0 if net > 0 else -1.0
        adding = {
            key: w[key] * sum(legs.values())
            for key, legs in self.exposures.items()
            if key in w and w[key] * sum(legs.values()) * sign > 0
        }
        total = abs(sum(adding.values()))
        # The sleeves on the side of the net delta hold at least all of it, so one cut is exact.
        headroom = max(0.5, min(1.0, float(self.policy.coin_cap_headroom)))
        cut = min(1.0, (abs(net) - headroom * cap) / total) if total > 0 else 0.0
        for key in adding:
            w[key] *= 1.0 - cut
        return False

    def overlay_scale(self, held: dict[str, float], overlay: dict[str, float], *, tolerance: float = 0.0) -> float:
        """Largest share of the unfunded overlay that keeps the book's coin, net delta and XS limits.

        The overlay adds the same legs as the physical weight, so ``limit`` alone would let it carry the
        book past every cap. One common factor keeps each basket whole and never touches physical weights.
        ``tolerance`` lets each limit be exceeded by that relative amount before the overlay counts as over it.
        """
        base = coin_weights(held, self.exposures)
        extra = coin_weights(overlay, self.exposures)
        limits = [(base.get(coin, 0.0), leg, self.cap_for(coin)) for coin, leg in extra.items()]
        if self.policy.net_delta_cap > 0.0:
            limits.append((sum(base.values()), sum(extra.values()), self.policy.net_delta_cap * self.nav_ratio))
        limits.append(
            (sum(held.get(k, 0.0) for k in XS), sum(overlay.get(k, 0.0) for k in XS), self.policy.xs_cap)
        )
        scale = 1.0
        for have, add, cap in limits:
            if abs(add) <= 1e-12 or abs(have + add) <= cap * (1.0 + tolerance) + 1e-10:
                continue
            # Room on the side the overlay pushes to; none when the physical book already uses it up.
            room = cap - have if add > 0 else cap + have
            scale = min(scale, max(0.0, 0.99 * room / abs(add)))
        return scale

    def net_delta(self, weights: dict[str, float]) -> float:
        """Signed net delta of the book as a share of NAV."""
        return sum(coin_weights(weights, self.exposures).values())

    def needs_reduction(self, held: dict[str, float]) -> bool:
        limited = self.limit(held, held)
        return any(limited[k] < v - 1e-9 for k, v in held.items() if k not in (RESERVE, CASH))

    def broken_limit(self, held: dict[str, float]) -> dict[str, Any]:
        """The first limit the held weights break, in the order ``limit`` applies them, for the rebalance journal."""
        delta = coin_weights(held, self.exposures)
        worst = max(delta, key=lambda c: cap_usage(delta[c], self.cap_for(c)), default="")
        closed = sum(held.get(key, 0.0) for key in self.policy.quarantined_sleeves())
        net_cap = self.policy.net_delta_cap * self.nav_ratio if self.policy.net_delta_cap > 0.0 else float("inf")
        shares = (
            ("closed_sleeve", "", closed, 0.0),
            ("cta_cap", "", held.get("crisis_cta", 0.0), self.policy.cta_cap),
            ("xs_cap", "", sum(held.get(key, 0.0) for key in XS), self.policy.xs_cap),
            ("coin_cap", worst, abs(delta.get(worst, 0.0)), self.cap_for(worst)),
            ("net_delta_cap", "", abs(sum(delta.values())), net_cap),
        )
        name, coin, value, cap = next((s for s in shares if s[2] > s[3] + 1e-10), ("", "", 0.0, 0.0))
        if self.mode == "defensive" and any(held.get(key, 0.0) > 0.0 for key in RISK_ON):
            name, coin, value, cap = "loss_budget", "", 0.0, 0.0
        return {
            "risk_limit": name or None,
            "risk_coin": coin or None,
            "risk_value_pct": round(100 * value, 4) if cap else None,
            "risk_limit_pct": round(100 * cap, 4) if cap else None,
        }


def _position_mark(
    mid: float, fallback: float, identity: list[float], previous: Any,
    *, now_ms: int, monitoring: bool, stop_only: bool = False, expired: bool = False,
) -> dict[str, Any]:
    """Carry the original observation time, never the time of a retry without a quote.

    A tick waits for a fresh quote once the last one is too old. ``stop_only`` ticks go on at that price: they sell a
    broken issuer of the Yield Stack and trade nothing else. The mark is then ``expired``, and an ordinary tick after
    it waits as before.
    """
    mark: dict[str, Any] = {"identity": identity, "price": fallback}
    if mid > 0:
        expired = False
        mark["price"] = mid
        if monitoring:
            mark["observed_ms"] = now_ms
    elif isinstance(previous, dict) and previous.get("identity") == identity:
        observed = as_int(previous.get("observed_ms"))
        price = as_float(previous.get("price"))
        if observed > 0 and price > 0:
            if monitoring:
                mark["observed_ms"] = observed
            expired = price != fallback and not 0 <= now_ms - observed <= WATCH_PRICE_TTL_MS
            mark["price"] = price
    if expired and not monitoring:
        if not stop_only:
            raise ValueError("Risk watch price expired, waiting for a fresh quote")
        mark["expired"] = True
    return mark


def marked_xs_book(
    root: Path,
    mids: dict[str, float],
    accepted: dict[str, Any] | None = None,
    *,
    watch_marks: dict[str, Any] | None = None,
    now_ms: int = 0,
    monitoring: bool = False,
    allocations: dict[str, float] | None = None,
    stop_only: bool = False,
    portfolio_id: str = "autopilot",
) -> tuple[dict[str, float], dict[str, dict[str, float]], dict[str, Any]]:
    """One set of marks for both NAV and delta. Never overwrite child positions."""
    marked = {}
    exposures = {}
    checkpoints: dict[str, Any] = {}
    for name in XS:
        path = root / book_path(portfolio_id, f"hl_{name}/state.json")
        funded = as_float((allocations or {}).get(name)) > 0
        child = (read_state(path) if funded else read_json_safe(path)) or {}
        equity = as_float(child.get("equity_usd"))
        if funded and equity <= 0:
            raise ValueError(f"Unusable funded basket checkpoint for {name}")
        observed = ((watch_marks or {}).get(name) or {}) if monitoring or funded else {}
        if equity <= 0.0:
            continue
        child_ms = as_int(child.get("last_tick_ms"))
        prior = (accepted or {}).get(name) or {}
        prices: dict[str, Any] = {}
        legs: dict[str, float] = {}
        for key, pos in (child.get("positions") or {}).items():
            if not isinstance(pos, dict):
                continue
            symbol = pos.get("coin") or key
            coin = risk_underlying(symbol)
            mid = as_float(mids.get(symbol))
            last = as_float(pos.get("last_mark_px"))
            qty = as_float(pos.get("qty"))
            sign = -1 if str(pos.get("side")).lower() in {"short", "sell", "s"} else 1
            nominal = as_float(pos.get("signed_notional_usd"), sign * abs(as_float(pos.get("notional_usd"))))
            if qty and last > 0:
                # Reuse only marks for this exact child position. A fresh child
                # ledger already contains the move since its previous price.
                checkpoint = prior.get(symbol) or {}
                identity = [child_ms, as_int(pos.get("opened_ms")), last, qty]
                if checkpoint.get("identity") != identity:
                    checkpoint = {}
                fallback = as_float(checkpoint.get("price"), last)
                prices[symbol] = _position_mark(
                    mid, fallback, identity, observed.get(symbol), now_ms=now_ms, monitoring=monitoring,
                    stop_only=stop_only, expired=bool(checkpoint.get("expired")),
                )
                price = prices[symbol]["price"]
                equity += qty * (price - last)
                nominal = qty * price
            legs[coin] = legs.get(coin, 0.0) + nominal
        checkpoints[name] = prices
        marked[name] = max(0.0, equity)
        exposures[name] = {k: v / max(1.0, equity) for k, v in legs.items()}
    return marked, exposures, checkpoints


def _watch_for_tick(out_dir: Path, last_ms: int, now_ms: int) -> dict[str, Any]:
    watch = read_json_safe(out_dir / "risk_watch.json") or {}
    ts = as_int(watch.get("ts_ms"))
    if (
        as_int(watch.get("base_tick_ms")) == last_ms
        and last_ms < ts <= now_ms
        and isinstance(watch.get("budget"), dict)
    ):
        return watch
    return {}


def read_watch(out_dir: Path, last_ms: int, now_ms: int) -> dict[str, Any]:
    watch = _watch_for_tick(out_dir, last_ms, now_ms)
    return watch if as_int(watch.get("ts_ms")) // DAY_MS == now_ms // DAY_MS else {}


def check_paper_book(
    root: Path,
    *,
    now_ms: int,
    mids: dict[str, float],
    portfolio_id: str = "autopilot",
    policy: PaperRiskPolicy | None = None,
) -> bool:
    """Persist an estimate only. The allocator owns all NAV and position writes.

    ``portfolio_id`` picks the fund portfolio (the primary Autopilot by default, or a virtual portfolio of
    ``config/portfolios``) and ``policy`` its risk policy (``PRODUCTION_RISK_POLICY`` for the primary). The
    watch file lands in that portfolio's own directory, where its next tick reads it. Without ``policy`` the
    limits are the live fund's own (``config/portfolios/autopilot.yaml``).
    """
    out_dir = portfolio_store(root, portfolio_id).root
    state = read_json_safe(out_dir / "state.json") or {}
    last_ms = as_int(state.get("last_tick_ms"))
    net = as_float(state.get("net_equity_usd"))
    gross = as_float(state.get("gross_equity_usd"))
    if net <= 0 or gross <= 0 or not 0 < last_ms < now_ms or state.get("nav_guard_pending_ms"):
        return False
    prior = (state.get("risk_telemetry") or {}).get("loss_budget") or {}
    watch = _watch_for_tick(out_dir, last_ms, now_ms)
    alloc = state.get("sleeve_allocations_usd") or {}
    baselines = state.get("last_sleeve_equities") or {}
    # Last minute's price is an estimate, never an accepted NAV. Reset the fallback on
    # a new allocator tick. For XS the child timestamp, quantity and cost basis must also match.
    previous_marks = watch.get("price_checkpoints") or {}
    marked, xs_exposures, checkpoints = marked_xs_book(
        root, mids, state.get("xs_valuation_marks"), watch_marks=previous_marks, now_ms=now_ms, monitoring=True, portfolio_id=portfolio_id,
    )
    marked_alloc = {key: as_float(v) for key, v in alloc.items()}
    raw_overlay = state.get("portable_alpha_overlay_usd")
    overlay_map = (
        {str(k): max(0.0, as_float(v)) for k, v in raw_overlay.items() if as_float(v) > 0.0}
        if isinstance(raw_overlay, dict)
        else {}
    )
    marked_overlay = dict(overlay_map)
    changes: dict[str, float] = {}
    required: set[str] = set()
    missing_books: list[str] = []
    frozen: list[str] = []
    for name, folder in {**telemetry_sleeve_folders(), **SHADOW_ORTHOGONAL_SLEEVE_FOLDERS}.items():
        base = as_float(baselines.get(name))
        size = as_float(alloc.get(name))
        ov_size = overlay_map.get(name, 0.0)
        if size <= 0 and ov_size <= 0:
            continue
        if base <= 0:
            missing_books.append(name)
            continue
        if name in marked:
            equity = marked[name]
            required.update(checkpoints[name])
        else:
            child = read_json_safe(root / book_path(portfolio_id, f"{folder}/state.json")) or {}
            equity = as_float(child.get("equity_usd"), -1.0)
            if equity < 0:
                missing_books.append(name)
                if name not in XS:  # the tick keeps this book as it is, so it cannot be a reason to wake the fund
                    frozen.append(name)
                continue
        if (first_ms := first_tick_ms(root / book_path(portfolio_id, f"{folder}/ticks.parquet"))) > last_ms:
            capital = as_float((read_json_safe(root / book_path(portfolio_id, f"{folder}/state.json")) or {}).get("starting_capital_usd"))
            if started_again(base, capital, first_ms=first_ms, fund_ms=last_ms):
                equity = base  # the fund's next tick takes the new book's equity as the base
        phys_delta = (size * equity / base - size) if size > 0 else 0.0
        ov_delta = (ov_size * equity / base - ov_size) if ov_size > 0 else 0.0
        if size > 0:
            marked_alloc[name] = size + phys_delta
        if ov_size > 0:
            marked_overlay[name] = max(0.0, ov_size + ov_delta)
        changes[name] = phys_delta + ov_delta
    cta = state.get("cta_state") or {}
    cta_delta = 0.0
    cta_legs = {}
    cta_positions = held_cta_symbols(state)
    required.update(cta_positions)
    checkpoints["crisis_cta"] = {}
    for coin, qty in cta_positions.items():
        last = as_float((cta.get("last_closes") or {}).get(coin))
        if last <= 0:
            if "crisis_cta" not in missing_books:
                missing_books.append("crisis_cta")
            continue
        mid = as_float(mids.get(coin))
        mark = _position_mark(
            mid, last, [last_ms, last, qty], (previous_marks.get("crisis_cta") or {}).get(coin),
            now_ms=now_ms, monitoring=True,
        )
        checkpoints["crisis_cta"][coin] = mark
        price = mark["price"]
        cta_delta += qty * (price - last)
        cta_legs[coin] = qty * price
    if cta_legs:
        changes["crisis_cta"] = cta_delta
        capital = max(1.0, marked_alloc.get("crisis_cta", 0.0) + cta_delta)
        marked_alloc["crisis_cta"] = capital
        cta = {"weights": {key: leg / capital for key, leg in cta_legs.items()}}
    change = sum(changes.values())
    estimate = net * (1.0 + change / gross)
    if policy is None:
        # Imported here: the portfolio specs build on this module. Same file, same policy as the fund tick.
        from hl_quant.autopilot.portfolios.spec import primary_policy

        policy = primary_policy()
    seed = watch.get("budget") or prior or opening_budget(out_dir, now_ms, net, policy)
    budget = loss_budget(seed, now_ms=now_ms, prev_net=net, marked_net=estimate, policy=policy, accepted=False)
    held = {k: v / max(1.0, gross + change) for k, v in marked_alloc.items()}
    guard = reserve_guard(root, now_ms)
    last_guard = (state.get("risk_telemetry") or {}).get("reserve_guard") or {}
    limits = AllocationBudget.from_book(
        policy, root, cta, budget["mode"], net / gross, xs_exposures, reserve_blocked=guard.blocked,
        now_ms=now_ms, frozen=frozen,
    )
    overlay_usd = sum(marked_overlay.values())
    overlay_weights = {k: v / max(1.0, gross + change) for k, v in marked_overlay.items() if v > 0.0}
    overlay_weight = overlay_usd / max(1.0, gross + change)
    # A tick sizes the overlay to 99% of its room, so ordinary price noise crosses a limit within minutes. Wake the
    # portfolio only past a 2% relative excess; the hourly tick trims the rest.
    overlay_urgent = overlay_usd > 1.0 and (
        policy.portable_alpha_overlay_cap <= 0.0
        or budget["mode"] != "normal"
        or overlay_weight > policy.portable_alpha_overlay_cap + 1e-4
        or limits.overlay_scale(held, overlay_weights, tolerance=0.02) < 1.0 - 1e-6
    )
    issuer_prices = read_json_safe(root / ISSUER_PRICE_FILE)
    issuer_stops = IssuerPegs.read(issuer_prices, stopped={}, now_ms=now_ms).due_stops(held_issuers(state))
    urgent = (
        not prior
        or bool(issuer_stops)
        or (bool(last_guard) and guard.blocked != last_guard.get("blocked"))
        or budget["mode"] != prior.get("mode")
        or limits.needs_reduction(held)
        or overlay_urgent
    )
    write_json_atomic(
        out_dir / "risk_watch.json",
        {
            "base_tick_ms": last_ms,
            "ts_ms": now_ms,
            "budget": budget,
            "reserve_guard": guard.public(),
            "urgent": urgent,
            "has_mids": bool(mids),
            "estimated_net_usd": round(estimate, 4),
            "next_loss_buffer_usd": next_loss_buffer(budget, estimate, policy),
            "next_loss_allowance_usd": policy.loss_allowance(budget),
            "since_tick_usd": {name: round(delta * net / gross, 4) for name, delta in changes.items()},
            "quotes_required": len(required),
            "quotes_received": sum(as_float(mids.get(symbol)) > 0 for symbol in required),
            "missing_books": missing_books,
            **({"issuer_stops": issuer_stops} if issuer_stops else {}),
            "price_checkpoints": checkpoints,
        },
    )
    return urgent
