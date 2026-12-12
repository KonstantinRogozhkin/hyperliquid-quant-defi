"""Paper fund limits applied to both proposed and executable allocations."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.domain.strategy_registry import strategy_ids_by_engine, telemetry_sleeve_folders, xsec_engine_ids
from hl_quant.common.num import as_float, as_int
from hl_quant.hl_portfolio_netting import extract_sleeve_exposures_per_usd, risk_underlying

DAY_MS = 86_400_000
RESERVE = "tier0_lending_reserve"
XS = ("xs_funding_shock_paper", "xs_funding_vr_paper")
# Admit only the two reviewed baskets. Newly registered XS sleeves start in research.
QUARANTINE = (
    (frozenset(xsec_engine_ids()) - set(XS))
    | frozenset(strategy_ids_by_engine("pairs"))
    | {
        "mm_as_sleeve",
        "mm_paper_queue",
        "mm_paper",
        "metamodel_paper",
    }
)
RISK_ON = (*XS, *strategy_ids_by_engine("event", "listing"))
MODES = ("normal", "freeze", "defensive")


@dataclass(frozen=True)
class PaperRiskPolicy:
    xs_cap: float = 0.15
    cta_cap: float = 0.05
    coin_cap: float = 0.01

    def configure(self, cfg: AutopilotConfig) -> AutopilotConfig:
        return replace(
            cfg,
            max_directional_weight=min(cfg.max_directional_weight, self.cta_cap),
            min_crisis_cta_floor_weight=min(cfg.min_crisis_cta_floor_weight, self.cta_cap),
            min_stat_arb_weight=0.0,
            stat_arb_pre_gate_cap_weight=0.0,
            stat_arb_post_gate_target_weight=0.0,
            stat_arb_post_gate_cap_weight=0.0,
            min_xs_funding_shock_weight=0.0,
            min_xs_funding_vr_weight=0.0,
            max_xs_cluster_weight=min(cfg.max_xs_cluster_weight or self.xs_cap, self.xs_cap),
            # An overlay would restore exposure outside the physical sleeve limits.
            enable_portable_alpha_overlay=False,
            portable_alpha_rebal_deadband_pct=0.0,
        )


def opening_budget(directory: Path, now_ms: int, previous_net: float) -> dict[str, Any]:
    """Seed a mid-day upgrade from the last accepted close, not the deployment price."""
    ticks = directory / "ticks.parquet"
    if not ticks.is_file():
        return {}
    try:
        rows = pd.read_parquet(ticks, columns=["tick_ms", "net_equity_usd"])
    except (OSError, ValueError, KeyError):
        return {}
    rows = rows[(rows.tick_ms < now_ms) & (rows.net_equity_usd > 0)].sort_values("tick_ms")
    start = (now_ms // DAY_MS) * DAY_MS
    before = rows[rows.tick_ms < start]
    today = rows[rows.tick_ms >= start]
    if today.empty:
        return {}
    base = as_float(before.net_equity_usd.iloc[-1] if not before.empty else today.net_equity_usd.iloc[0], previous_net)
    budget: dict[str, Any] = {}
    for row in today.itertuples():
        budget = loss_budget(budget, now_ms=int(row.tick_ms), prev_net=base, marked_net=float(row.net_equity_usd))
    return budget


def loss_budget(
    previous: dict[str, Any],
    *,
    now_ms: int,
    prev_net: float,
    marked_net: float,
) -> dict[str, Any]:
    """Latch breaches through UTC midnight, including across retries and worker restarts."""
    day = now_ms // DAY_MS
    same_day = as_int(previous.get("day_utc"), -1) == day
    opening = as_float(previous.get("opening_net_usd"), prev_net) if same_day else prev_net
    opening = max(1.0, opening)
    peak = max(prev_net, marked_net, as_float(previous.get("peak_net_usd")))
    intraday = (opening - marked_net) / opening
    drawdown = (peak - marked_net) / max(peak, 1.0)
    level = 2 if intraday >= 0.002 or drawdown >= 0.005 else int(intraday >= 0.001)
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


def coin_weights(weights: dict[str, float], exposures: dict[str, dict[str, float]]) -> dict[str, float]:
    result: dict[str, float] = {}
    for sleeve, legs in exposures.items():
        for coin, leg in legs.items():
            result[coin] = result.get(coin, 0.0) + weights.get(sleeve, 0.0) * leg
    return result


@dataclass(frozen=True)
class AllocationBudget:
    policy: PaperRiskPolicy
    exposures: dict[str, dict[str, float]]
    mode: str
    nav_ratio: float

    @classmethod
    def from_book(
        cls,
        policy: PaperRiskPolicy,
        root: Path,
        cta: dict[str, Any],
        mode: str,
        nav_ratio: float,
        xs_exposures: dict[str, dict[str, float]] | None = None,
    ) -> AllocationBudget:
        exposures, _ = extract_sleeve_exposures_per_usd(root, cta_state=cta, include_hedges=True)
        exposures.update(xs_exposures or {})
        return cls(policy, exposures, mode, min(1.0, max(0.0, nav_ratio)))

    def limit(self, proposed: dict[str, float], held: dict[str, float]) -> dict[str, float]:
        w = dict(proposed)
        for key in w:
            if key in QUARANTINE or (self.mode == "defensive" and key in RISK_ON):
                w[key] = 0.0
            elif self.mode != "normal" and key != RESERVE:
                w[key] = min(w[key], held.get(key, 0.0))
        if w.get("crisis_cta", 0.0) > self.policy.cta_cap:
            w["crisis_cta"] = 0.99 * self.policy.cta_cap
        total_xs = sum(w.get(key, 0.0) for key in XS)
        if total_xs > self.policy.xs_cap:
            for key in XS:
                if key in w:
                    w[key] *= 0.99 * self.policy.xs_cap / total_xs

        # Scale whole baskets. Never trade one leg of a hedge to meet a portfolio cap.
        # Rechecking after each cut also catches an offset removed on another coin.
        cap = self.policy.coin_cap * self.nav_ratio
        for _ in range(8):
            delta = coin_weights(w, self.exposures)
            worst = max(delta, key=lambda c: abs(delta[c]), default="")
            if abs(delta.get(worst, 0.0)) <= cap + 1e-10:
                break
            factor = 0.99 * cap / abs(delta[worst])
            for key, legs in self.exposures.items():
                if key in w and legs.get(worst):
                    w[key] *= factor
        else:
            # Overlapping baskets can converge slowly. One common factor is exact.
            peak = max(map(abs, coin_weights(w, self.exposures).values()), default=0.0)
            if peak > cap:
                for key in self.exposures.keys() & w.keys():
                    w[key] *= 0.99 * cap / peak
        w[RESERVE] = max(0.0, 1.0 - sum(v for k, v in w.items() if k != RESERVE))
        return w

    def needs_reduction(self, held: dict[str, float]) -> bool:
        limited = self.limit(held, held)
        return any(limited[k] < v - 1e-9 for k, v in held.items() if k != RESERVE)


def marked_xs_book(
    root: Path,
    mids: dict[str, float],
    accepted: dict[str, Any] | None = None,
) -> tuple[dict[str, float], dict[str, dict[str, float]], dict[str, Any]]:
    """One set of marks for both NAV and delta. Never overwrite child positions."""
    marked = {}
    exposures = {}
    checkpoints: dict[str, Any] = {}
    for name in XS:
        child = read_json_safe(root / f"hl_{name}" / "state.json") or {}
        equity = as_float(child.get("equity_usd"))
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
                fallback = as_float(checkpoint.get("price"), last) if checkpoint.get("identity") == identity else last
                price = mid if mid > 0 else fallback
                prices[symbol] = {"price": price, "identity": identity}
                equity += qty * (price - last)
                nominal = qty * price
            legs[coin] = legs.get(coin, 0.0) + nominal
        checkpoints[name] = prices
        marked[name] = max(0.0, equity)
        exposures[name] = {k: v / max(1.0, equity) for k, v in legs.items()}
    return marked, exposures, checkpoints


def read_watch(out_dir: Path, last_ms: int, now_ms: int) -> dict[str, Any]:
    watch = read_json_safe(out_dir / "risk_watch.json") or {}
    ts = as_int(watch.get("ts_ms"))
    if (
        as_int(watch.get("base_tick_ms")) == last_ms
        and last_ms < ts <= now_ms
        and ts // DAY_MS == now_ms // DAY_MS
        and isinstance(watch.get("budget"), dict)
    ):
        return watch
    return {}


def check_paper_book(root: Path, *, now_ms: int, mids: dict[str, float]) -> bool:
    """Persist an estimate only. The allocator owns all NAV and position writes."""
    out_dir = root / "hl_autopilot"
    state = read_json_safe(out_dir / "state.json") or {}
    last_ms = as_int(state.get("last_tick_ms"))
    net = as_float(state.get("net_equity_usd"))
    gross = as_float(state.get("gross_equity_usd"))
    if net <= 0 or gross <= 0 or not 0 < last_ms < now_ms or state.get("nav_guard_pending_ms"):
        return False
    prior = (state.get("risk_telemetry") or {}).get("loss_budget") or {}
    watch = read_watch(out_dir, last_ms, now_ms)
    alloc = state.get("sleeve_allocations_usd") or {}
    baselines = state.get("last_sleeve_equities") or {}
    marked, xs_exposures, _ = marked_xs_book(root, mids, state.get("xs_valuation_marks"))
    marked_alloc = {key: as_float(v) for key, v in alloc.items()}
    change = 0.0
    for name, folder in telemetry_sleeve_folders().items():
        base = as_float(baselines.get(name))
        size = as_float(alloc.get(name))
        if size <= 0 or base <= 0:
            continue
        if name in marked:
            equity = marked[name]
        else:
            child = read_json_safe(root / folder / "state.json") or {}
            equity = as_float(child.get("equity_usd"), base)
        marked_alloc[name] = size * equity / base
        change += marked_alloc[name] - size
    cta = state.get("cta_state") or {}
    cta_delta = 0.0
    cta_legs = {}
    for coin, qty in (cta.get("positions_qty") or {}).items():
        last = as_float((cta.get("last_closes") or {}).get(coin))
        mid = as_float(mids.get(coin))
        if last > 0 and mid > 0:
            cta_delta += as_float(qty) * (mid - last)
        if last > 0:
            cta_legs[coin] = as_float(qty) * (mid if mid > 0 else last)
    if cta_legs:
        change += cta_delta
        capital = max(1.0, marked_alloc.get("crisis_cta", 0.0) + cta_delta)
        marked_alloc["crisis_cta"] = capital
        cta = {"weights": {key: leg / capital for key, leg in cta_legs.items()}}
    estimate = net * (1.0 + change / gross)
    seed = watch.get("budget") or prior or opening_budget(out_dir, now_ms, net)
    budget = loss_budget(seed, now_ms=now_ms, prev_net=net, marked_net=estimate)
    held = {k: v / max(1.0, gross + change) for k, v in marked_alloc.items()}
    limits = AllocationBudget.from_book(PaperRiskPolicy(), root, cta, budget["mode"], net / gross, xs_exposures)
    urgent = (
        not prior
        or budget["mode"] != prior.get("mode")
        or limits.needs_reduction(held)
        or bool(state.get("portable_alpha_overlay_usd"))
    )
    write_json_atomic(
        out_dir / "risk_watch.json",
        {
            "base_tick_ms": last_ms,
            "ts_ms": now_ms,
            "budget": budget,
            "urgent": urgent,
            "has_mids": bool(mids),
            "estimated_net_usd": round(estimate, 4),
        },
    )
    return urgent
