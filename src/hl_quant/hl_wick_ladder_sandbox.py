"""Wick Ladder Liquidation-Bounce Sandbox Module (Wave 7 P2).

Strictly isolated research sandbox (``SANDBOX_ONLY = True``, ``autopilot_eligible = False``)
implementing a passive multi-rung ALO limit ladder designed to capture forced liquidation
wicks with strict stop-loss, strict time-stop, and the three mandatory audit stress
diagnostics:

1. ``compute_ex_top_k_cascade_pnl(trades, k=5)`` — verifies profitability is not an artifact
   of only the top-``k`` liquidation events.
2. ``analyze_cascade_clustering(events, window_hours=24.0)`` — detects consecutive multi-wave
   liquidation cascades triggering simultaneous stops across multiple rungs and coins.
3. ``compute_reversal_correlation_matrix(coin_returns_by_event)`` — measures cross-coin
   correlation during cascade reversals to cap simultaneous multi-coin ladder exposure.

Never eligible for Autopilot allocation until out-of-sample stress gates are explicitly
verified and approved.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np

# Hard sandbox isolation flags — Autopilot must never allocate live/prod capital here.
SANDBOX_ONLY: bool = True
AUTOPILOT_ELIGIBLE: bool = False
autopilot_eligible: bool = False


def _finite_f(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


@dataclass(frozen=True, slots=True)
class WickLadderConfig:
    """Configuration for the isolated passive liquidation-bounce wick ladder."""

    rungs_pct: tuple[float, ...] = (2.5, 4.0, 6.0)
    geometric_weight_ratio: float = 1.6
    total_ladder_notional_usd: float = 1_000.0
    stop_loss_pct: float = 2.0
    take_profit_pct: float = 1.8
    time_stop_sec: float = 900.0
    maker_fee_bps: float = 1.5  # Passive ALO entry fee
    taker_fee_bps: float = 4.5  # Taker IOC stop-loss / time-stop exit fee
    stop_slippage_bps: float = 8.0  # Adverse taker sweep slippage on liquidation stop-out
    entry_order_type: str = "Alo"
    stop_order_type: str = "Ioc"
    take_profit_order_type: str = "Alo"
    max_concurrent_coins: int = 3
    max_pairwise_reversal_corr: float = 0.70
    ex_top_k_default: int = 5
    cluster_window_hours: float = 24.0
    sandbox_only: bool = True
    autopilot_eligible: bool = False

    def __post_init__(self) -> None:
        if not self.sandbox_only or self.autopilot_eligible:
            raise ValueError(
                "hl_wick_ladder_sandbox is strictly SANDBOX_ONLY=True and autopilot_eligible=False"
            )
        if not self.rungs_pct:
            raise ValueError("rungs_pct must contain at least one rung")
        prev = 0.0
        for r in self.rungs_pct:
            rf = float(r)
            if not math.isfinite(rf) or rf <= prev or rf >= 95.0:
                raise ValueError(
                    f"rungs_pct must be strictly increasing finite percentages in (0, 95): got {self.rungs_pct}"
                )
            prev = rf
        if not math.isfinite(self.geometric_weight_ratio) or self.geometric_weight_ratio < 1.0:
            raise ValueError("geometric_weight_ratio must be finite and >= 1.0")
        if not math.isfinite(self.total_ladder_notional_usd) or self.total_ladder_notional_usd <= 0.0:
            raise ValueError("total_ladder_notional_usd must be > 0")
        if not math.isfinite(self.stop_loss_pct) or self.stop_loss_pct <= 0.0:
            raise ValueError("stop_loss_pct must be > 0")
        if not math.isfinite(self.take_profit_pct) or self.take_profit_pct <= 0.0:
            raise ValueError("take_profit_pct must be > 0")
        if not math.isfinite(self.time_stop_sec) or self.time_stop_sec <= 0.0:
            raise ValueError("time_stop_sec must be > 0")
        if self.entry_order_type != "Alo":
            raise ValueError("Wick ladder entries must be passive maker ALO orders ('Alo')")
        if self.stop_order_type != "Ioc":
            raise ValueError("Wick ladder stop exits must be taker IOC orders ('Ioc')")

    def geometric_weights(self) -> tuple[float, ...]:
        """Return normalized geometric notional weights summing to 1.0 across rungs."""
        raw = [self.geometric_weight_ratio**i for i in range(len(self.rungs_pct))]
        tot = sum(raw)
        return tuple(w / tot for w in raw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class LadderRung:
    """Single passive ALO limit rung in a liquidation-bounce wick ladder."""

    rung_index: int
    offset_pct: float
    limit_px: float
    weight: float
    notional_usd: float
    qty: float
    side: str
    order_type: str = "Alo"
    maker_fee_bps: float = 1.5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class WickLadderTradeResult:
    """Simulated execution outcome of a single wick-ladder cascade event."""

    event_id: str
    coin: str
    ts_ms: int
    side: str
    anchor_px: float
    rungs_filled: int
    filled_rung_indices: tuple[int, ...]
    filled_notional_usd: float
    filled_qty: float
    avg_entry_px: float
    exit_px: float
    exit_reason: str
    entry_order_type: str
    exit_order_type: str
    gross_pnl_usd: float
    fees_and_slippage_usd: float
    net_pnl_usd: float
    return_bps: float
    hold_sec: float
    stopped_out: bool
    sandbox_only: bool = True
    autopilot_eligible: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ExTopKCascadeReport:
    """Audit Diagnostic 1: Ex-Top-K cascade profitability concentration check."""

    k: int
    total_trades: int
    total_net_pnl_usd: float
    top_k_pnl_usd: float
    ex_top_k_net_pnl_usd: float
    top_k_profit_share: float
    top_k_event_ids: tuple[str, ...]
    is_concentrated_artifact: bool
    passes_gate: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CascadeClusteringReport:
    """Audit Diagnostic 2: Consecutive multi-wave cascade clustering & simultaneous stop risk."""

    window_hours: float
    total_events: int
    cluster_count: int
    clustered_event_share: float
    max_cluster_events: int
    max_simultaneous_stops: int
    max_coins_stopped_in_window: int
    max_rungs_stopped_in_window: int
    worst_cluster_pnl_usd: float
    multi_wave_stop_risk_flagged: bool
    clusters: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ReversalCorrelationReport:
    """Audit Diagnostic 3: Cross-coin cascade-reversal correlation & exposure cap."""

    coins: tuple[str, ...]
    correlation_matrix: dict[str, dict[str, float]]
    avg_off_diagonal_corr: float
    max_off_diagonal_corr: float
    high_corr_pairs: list[tuple[str, str, float]]
    effective_independent_bets: float
    recommended_max_concurrent_coins: int
    recommended_exposure_scale: float
    insufficient_pairs: list[tuple[str, str]] = field(default_factory=list)
    has_incomplete_evidence: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_wick_ladder_rungs(
    anchor_px: float,
    *,
    side: str = "buy",
    cfg: WickLadderConfig = WickLadderConfig(),
    notional_scale: float = 1.0,
) -> list[LadderRung]:
    """Construct passive ALO multi-rung limit ladder with geometric notional weights."""
    if not math.isfinite(anchor_px) or anchor_px <= 0.0:
        raise ValueError(f"anchor_px must be finite and > 0; got {anchor_px}")
    side_norm = str(side).strip().lower()
    if side_norm not in ("buy", "sell"):
        raise ValueError(f"side must be 'buy' or 'sell'; got {side!r}")
    scale = max(0.0, _finite_f(notional_scale, 1.0))
    total_ntl = cfg.total_ladder_notional_usd * scale
    weights = cfg.geometric_weights()

    rungs: list[LadderRung] = []
    for idx, (offset_pct, w) in enumerate(zip(cfg.rungs_pct, weights, strict=True)):
        if side_norm == "buy":
            limit_px = anchor_px * (1.0 - offset_pct / 100.0)
        else:
            limit_px = anchor_px * (1.0 + offset_pct / 100.0)
        rung_ntl = total_ntl * w
        qty = rung_ntl / limit_px if limit_px > 0.0 else 0.0
        rungs.append(
            LadderRung(
                rung_index=idx,
                offset_pct=round(float(offset_pct), 4),
                limit_px=round(float(limit_px), 8),
                weight=round(float(w), 6),
                notional_usd=round(float(rung_ntl), 4),
                qty=round(float(qty), 8),
                side=side_norm,
                order_type=cfg.entry_order_type,
                maker_fee_bps=cfg.maker_fee_bps,
            )
        )
    return rungs


def _parse_path_bar(bar: Any) -> tuple[float, float, float, float]:
    """Normalize a price-path bar into ``(elapsed_sec, low_px, high_px, close_px)``."""
    if isinstance(bar, Mapping):
        t_sec = _finite_f(bar.get("elapsed_sec", bar.get("sec", bar.get("t"))), 0.0)
        px = _finite_f(bar.get("close", bar.get("px", bar.get("mid_px"))), 0.0)
        low = _finite_f(bar.get("low", px), px)
        high = _finite_f(bar.get("high", px), px)
        return t_sec, min(low, px), max(high, px), px
    if isinstance(bar, (tuple, list)):
        if len(bar) == 2:
            t_sec = _finite_f(bar[0], 0.0)
            px = _finite_f(bar[1], 0.0)
            return t_sec, px, px, px
        if len(bar) >= 4:
            t_sec = _finite_f(bar[0], 0.0)
            low = _finite_f(bar[1], 0.0)
            high = _finite_f(bar[2], 0.0)
            close = _finite_f(bar[3], 0.0)
            return t_sec, min(low, close), max(high, close), close
    raise ValueError(f"Unsupported price_path bar format: {bar!r}")


def simulate_wick_ladder_event(
    *,
    event_id: str,
    coin: str,
    ts_ms: int,
    anchor_px: float,
    price_path: Sequence[Any],
    side: str = "buy",
    cfg: WickLadderConfig = WickLadderConfig(),
    notional_scale: float = 1.0,
) -> WickLadderTradeResult:
    """Simulate passive ALO ladder fills with conservative stop-loss and strict time-stop.

    Entry fills pay ``maker_fee_bps`` (ALO). Stop-loss exits pay ``taker_fee_bps + stop_slippage_bps``
    (IOC). When both stop-loss and take-profit are touched in the same bar, stop-loss wins
    conservatively.
    """
    rungs = build_wick_ladder_rungs(anchor_px, side=side, cfg=cfg, notional_scale=notional_scale)
    side_norm = rungs[0].side
    sgn = 1.0 if side_norm == "buy" else -1.0

    filled_flags = [False] * len(rungs)
    filled_indices: list[int] = []
    filled_qty = 0.0
    filled_notional = 0.0
    entry_fees_usd = 0.0
    first_fill_sec: float | None = None

    exit_px = 0.0
    exit_reason = "unfilled"
    exit_order_type = cfg.entry_order_type
    exit_fee_slip_usd = 0.0
    hold_sec = 0.0
    last_close = anchor_px
    last_sec = 0.0

    for raw_bar in price_path:
        t_sec, low_px, high_px, close_px = _parse_path_bar(raw_bar)
        if close_px <= 0.0 or low_px <= 0.0 or high_px <= 0.0:
            continue

        # 0. Enforce holding deadline BEFORE processing any post-deadline rung fills or maker TP:
        # an expired ladder must exit immediately via IOC stop/time-stop instead of acquiring
        # new exposure or taking favorable maker exits past cfg.time_stop_sec.
        if filled_qty > 0.0 and first_fill_sec is not None:
            elapsed_hold = max(0.0, t_sec - first_fill_sec)
            if elapsed_hold >= cfg.time_stop_sec:
                cur_avg = filled_notional / filled_qty
                cur_stop = (
                    cur_avg * (1.0 - cfg.stop_loss_pct / 100.0)
                    if side_norm == "buy"
                    else cur_avg * (1.0 + cfg.stop_loss_pct / 100.0)
                )
                hit_stop = (low_px <= cur_stop) if side_norm == "buy" else (high_px >= cur_stop)
                if hit_stop:
                    exit_px = min(cur_stop, high_px) if side_norm == "buy" else max(cur_stop, low_px)
                    exit_reason = "stop_loss"
                    exit_order_type = cfg.stop_order_type
                    exit_fee_slip_usd = (filled_qty * exit_px) * ((cfg.taker_fee_bps + cfg.stop_slippage_bps) / 1e4)
                else:
                    exit_px = close_px
                    exit_reason = "time_stop"
                    exit_order_type = cfg.stop_order_type
                    exit_fee_slip_usd = (filled_qty * exit_px) * (cfg.taker_fee_bps / 1e4)
                hold_sec = elapsed_hold
                break

        last_close = close_px
        last_sec = t_sec

        # 1. Process rung fills and stop crossings in conservative price-path order
        # (shallowest rung -> deeper rungs): if an already-open position crosses its
        # active stop BEFORE reaching a deeper unfilled rung, stop out first so averaging
        # down on a cascade bar can never erase an already-crossed stop.
        bar_had_new_fill = False
        stopped_in_path = False
        triggered_stop_px = 0.0
        for idx, rung in enumerate(rungs):
            if filled_flags[idx]:
                continue
            touched = (low_px <= rung.limit_px) if side_norm == "buy" else (high_px >= rung.limit_px)
            if not touched:
                continue
            if filled_qty > 0.0:
                cur_avg = filled_notional / filled_qty
                cur_stop = (
                    cur_avg * (1.0 - cfg.stop_loss_pct / 100.0)
                    if side_norm == "buy"
                    else cur_avg * (1.0 + cfg.stop_loss_pct / 100.0)
                )
                crossed_stop_before_rung = (
                    (cur_stop >= rung.limit_px and low_px <= cur_stop)
                    if side_norm == "buy"
                    else (cur_stop <= rung.limit_px and high_px >= cur_stop)
                )
                if crossed_stop_before_rung:
                    stopped_in_path = True
                    triggered_stop_px = cur_stop
                    break
            filled_flags[idx] = True
            filled_indices.append(idx)
            filled_qty += rung.qty
            filled_notional += rung.notional_usd
            entry_fees_usd += rung.notional_usd * (cfg.maker_fee_bps / 1e4)
            bar_had_new_fill = True
            if first_fill_sec is None:
                first_fill_sec = t_sec

        if filled_qty <= 0.0 or first_fill_sec is None:
            continue

        avg_entry = filled_notional / filled_qty
        elapsed_hold = max(0.0, t_sec - first_fill_sec)

        if stopped_in_path:
            stop_px = triggered_stop_px
            stop_hit = True
            tp_px = 0.0
            tp_hit = False
        elif side_norm == "buy":
            stop_px = avg_entry * (1.0 - cfg.stop_loss_pct / 100.0)
            tp_px = avg_entry * (1.0 + cfg.take_profit_pct / 100.0)
            stop_hit = low_px <= stop_px
            # Avoid pre-drop high lookahead on the entry bar: require close >= tp_px on bars with new fills.
            tp_hit = (close_px >= tp_px) if bar_had_new_fill else (high_px >= tp_px)
        else:
            stop_px = avg_entry * (1.0 + cfg.stop_loss_pct / 100.0)
            tp_px = avg_entry * (1.0 - cfg.take_profit_pct / 100.0)
            stop_hit = high_px >= stop_px
            tp_hit = (close_px <= tp_px) if bar_had_new_fill else (low_px <= tp_px)

        # 2. Strict stop-loss evaluated BEFORE take-profit (conservative intra-bar ordering)
        if stop_hit:
            exit_px = min(stop_px, high_px) if side_norm == "buy" else max(stop_px, low_px)
            exit_reason = "stop_loss"
            exit_order_type = cfg.stop_order_type
            exit_notional = filled_qty * exit_px
            exit_fee_slip_usd = exit_notional * ((cfg.taker_fee_bps + cfg.stop_slippage_bps) / 1e4)
            hold_sec = elapsed_hold
            break

        # 3. Take-profit bounce exit
        if tp_hit:
            exit_px = tp_px
            exit_reason = "take_profit"
            exit_order_type = cfg.take_profit_order_type
            exit_notional = filled_qty * exit_px
            tp_fee_bps = cfg.maker_fee_bps if cfg.take_profit_order_type == "Alo" else cfg.taker_fee_bps
            exit_fee_slip_usd = exit_notional * (tp_fee_bps / 1e4)
            hold_sec = elapsed_hold
            break

        # 4. Strict time-stop exit (taker IOC)
        if elapsed_hold >= cfg.time_stop_sec:
            exit_px = close_px
            exit_reason = "time_stop"
            exit_order_type = cfg.stop_order_type
            exit_notional = filled_qty * exit_px
            exit_fee_slip_usd = exit_notional * (cfg.taker_fee_bps / 1e4)
            hold_sec = elapsed_hold
            break

    if filled_qty <= 0.0:
        return WickLadderTradeResult(
            event_id=str(event_id),
            coin=str(coin).strip().upper(),
            ts_ms=int(ts_ms),
            side=side_norm,
            anchor_px=round(anchor_px, 8),
            rungs_filled=0,
            filled_rung_indices=(),
            filled_notional_usd=0.0,
            filled_qty=0.0,
            avg_entry_px=0.0,
            exit_px=0.0,
            exit_reason="unfilled",
            entry_order_type=cfg.entry_order_type,
            exit_order_type=cfg.entry_order_type,
            gross_pnl_usd=0.0,
            fees_and_slippage_usd=0.0,
            net_pnl_usd=0.0,
            return_bps=0.0,
            hold_sec=0.0,
            stopped_out=False,
        )

    avg_entry = filled_notional / filled_qty
    if exit_reason == "unfilled":
        exit_px = last_close
        exit_reason = "end_of_path"
        exit_order_type = cfg.stop_order_type
        exit_fee_slip_usd = (filled_qty * exit_px) * (cfg.taker_fee_bps / 1e4)
        hold_sec = max(0.0, last_sec - (first_fill_sec or 0.0))

    gross_pnl = sgn * (exit_px - avg_entry) * filled_qty
    tot_cost = entry_fees_usd + exit_fee_slip_usd
    net_pnl = gross_pnl - tot_cost
    ret_bps = (net_pnl / filled_notional * 1e4) if filled_notional > 0.0 else 0.0

    return WickLadderTradeResult(
        event_id=str(event_id),
        coin=str(coin).strip().upper(),
        ts_ms=int(ts_ms),
        side=side_norm,
        anchor_px=round(anchor_px, 8),
        rungs_filled=len(filled_indices),
        filled_rung_indices=tuple(filled_indices),
        filled_notional_usd=round(filled_notional, 4),
        filled_qty=round(filled_qty, 8),
        avg_entry_px=round(avg_entry, 8),
        exit_px=round(exit_px, 8),
        exit_reason=exit_reason,
        entry_order_type=cfg.entry_order_type,
        exit_order_type=exit_order_type,
        gross_pnl_usd=round(gross_pnl, 4),
        fees_and_slippage_usd=round(tot_cost, 4),
        net_pnl_usd=round(net_pnl, 4),
        return_bps=round(ret_bps, 2),
        hold_sec=round(hold_sec, 2),
        stopped_out=(exit_reason == "stop_loss"),
    )


def _extract_trade_field(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        return item.get(key, default)
    return getattr(item, key, default)


def compute_ex_top_k_cascade_pnl(
    trades: Sequence[WickLadderTradeResult | Mapping[str, Any]],
    k: int = 5,
) -> ExTopKCascadeReport:
    """Audit Diagnostic 1: Verify profitability is NOT an artifact of just the top-``k`` cascades.

    Aggregates multi-coin trade PnL by ``event_id`` first, strips the ``k`` largest-PnL cascade
    events (removing every trade belonging to those events), and flags concentration whenever
    ``unique_events <= k``, ``ex_top_k_net_pnl_usd <= 0.0``, or ``top_k_profit_share > 0.70``.
    """
    k_eff = max(0, int(k))
    event_pnl: dict[str, float] = {}
    n_trades = 0
    for idx, t in enumerate(trades):
        rungs_filled = _extract_trade_field(t, "rungs_filled", None)
        exit_reason = str(_extract_trade_field(t, "exit_reason", "") or "")
        if exit_reason == "unfilled" or (rungs_filled is not None and int(rungs_filled) <= 0):
            continue
        pnl = _finite_f(_extract_trade_field(t, "net_pnl_usd", 0.0), 0.0)
        ev_id = str(_extract_trade_field(t, "event_id", f"event_{idx}") or f"event_{idx}")
        event_pnl[ev_id] = event_pnl.get(ev_id, 0.0) + pnl
        n_trades += 1

    n_events = len(event_pnl)
    if n_trades == 0 or n_events == 0:
        return ExTopKCascadeReport(
            k=k_eff,
            total_trades=0,
            total_net_pnl_usd=0.0,
            top_k_pnl_usd=0.0,
            ex_top_k_net_pnl_usd=0.0,
            top_k_profit_share=0.0,
            top_k_event_ids=(),
            is_concentrated_artifact=True,
            passes_gate=False,
        )

    ranked_events = sorted(((pnl, ev_id) for ev_id, pnl in event_pnl.items()), key=lambda x: x[0], reverse=True)
    top_slice = ranked_events[: min(k_eff, n_events)]
    total_pnl = sum(p for p, _ in ranked_events)
    top_k_pnl = sum(p for p, _ in top_slice)
    ex_top_k_pnl = total_pnl - top_k_pnl

    if total_pnl > 1e-12:
        profit_share = top_k_pnl / total_pnl
    elif top_k_pnl > 0.0:
        profit_share = 1.0
    else:
        profit_share = 0.0

    passes_gate = bool(n_events > k_eff and total_pnl > 0.0 and ex_top_k_pnl > 0.0)
    is_artifact = bool((not passes_gate) or profit_share > 0.70)

    return ExTopKCascadeReport(
        k=k_eff,
        total_trades=n_trades,
        total_net_pnl_usd=round(total_pnl, 4),
        top_k_pnl_usd=round(top_k_pnl, 4),
        ex_top_k_net_pnl_usd=round(ex_top_k_pnl, 4),
        top_k_profit_share=round(profit_share, 4),
        top_k_event_ids=tuple(ev_id for _, ev_id in top_slice),
        is_concentrated_artifact=is_artifact,
        passes_gate=passes_gate,
    )


def analyze_cascade_clustering(
    events: Sequence[WickLadderTradeResult | Mapping[str, Any]],
    *,
    window_hours: float = 24.0,
) -> CascadeClusteringReport:
    """Audit Diagnostic 2: Detect consecutive multi-wave cascades triggering simultaneous stops.

    Identifies both connected multi-wave cascade clusters (consecutive events spaced within
    ``window_hours``) and peak sliding-window simultaneous stops across rungs and coins.
    """
    win_h = max(0.05, _finite_f(window_hours, 24.0))
    win_ms = int(round(win_h * 3_600_000.0))

    rows: list[dict[str, Any]] = []
    for idx, ev in enumerate(events):
        ts_val = _extract_trade_field(ev, "ts_ms", _extract_trade_field(ev, "timestamp_ms", 0))
        ts_int = int(_finite_f(ts_val, 0.0))
        coin = str(_extract_trade_field(ev, "coin", "UNKNOWN") or "UNKNOWN").strip().upper()
        exit_reason = str(_extract_trade_field(ev, "exit_reason", "") or "")
        stopped_raw = _extract_trade_field(ev, "stopped_out", None)
        stopped = bool(stopped_raw) if stopped_raw is not None else (exit_reason == "stop_loss")
        rungs_filled = max(0, int(_finite_f(_extract_trade_field(ev, "rungs_filled", 1), 1.0)))
        net_pnl = _finite_f(_extract_trade_field(ev, "net_pnl_usd", 0.0), 0.0)
        ev_id = str(_extract_trade_field(ev, "event_id", f"event_{idx}") or f"event_{idx}")
        rows.append(
            {
                "event_id": ev_id,
                "ts_ms": ts_int,
                "coin": coin,
                "stopped_out": stopped,
                "rungs_filled": rungs_filled,
                "net_pnl_usd": net_pnl,
            }
        )

    n = len(rows)
    if n == 0:
        return CascadeClusteringReport(
            window_hours=win_h,
            total_events=0,
            cluster_count=0,
            clustered_event_share=0.0,
            max_cluster_events=0,
            max_simultaneous_stops=0,
            max_coins_stopped_in_window=0,
            max_rungs_stopped_in_window=0,
            worst_cluster_pnl_usd=0.0,
            multi_wave_stop_risk_flagged=False,
            clusters=[],
        )

    rows.sort(key=lambda r: r["ts_ms"])

    # 1. Connected multi-wave cascade chains (gap <= window_hours)
    chains: list[list[dict[str, Any]]] = [[rows[0]]]
    for row in rows[1:]:
        if (row["ts_ms"] - chains[-1][-1]["ts_ms"]) <= win_ms:
            chains[-1].append(row)
        else:
            chains.append([row])

    multi_clusters: list[dict[str, Any]] = []
    clustered_events_cnt = 0
    for ch in chains:
        if len(ch) < 2:
            continue
        clustered_events_cnt += len(ch)
        stop_rows = [r for r in ch if r["stopped_out"]]
        multi_clusters.append(
            {
                "start_ms": ch[0]["ts_ms"],
                "end_ms": ch[-1]["ts_ms"],
                "span_hours": round((ch[-1]["ts_ms"] - ch[0]["ts_ms"]) / 3_600_000.0, 3),
                "event_count": len(ch),
                "stop_count": len(stop_rows),
                "rungs_stopped": sum(r["rungs_filled"] for r in stop_rows),
                "coins": sorted({r["coin"] for r in ch}),
                "stopped_coins": sorted({r["coin"] for r in stop_rows}),
                "net_pnl_usd": round(sum(r["net_pnl_usd"] for r in ch), 4),
            }
        )

    # 2. Exact sliding-window burst statistics over [t_i, t_i + win_ms]
    max_win_events = 0
    max_sim_stops = 0
    max_coins_stopped = 0
    max_rungs_stopped = 0
    worst_win_pnl = float("inf")
    right = 0
    for left in range(n):
        t_lim = rows[left]["ts_ms"] + win_ms
        while right < n and rows[right]["ts_ms"] <= t_lim:
            right += 1
        win_slice = rows[left:right]
        win_cnt = len(win_slice)
        if win_cnt > max_win_events:
            max_win_events = win_cnt
        stops = [r for r in win_slice if r["stopped_out"]]
        if len(stops) > max_sim_stops:
            max_sim_stops = len(stops)
        coins_st = len({r["coin"] for r in stops})
        if coins_st > max_coins_stopped:
            max_coins_stopped = coins_st
        rungs_st = sum(r["rungs_filled"] for r in stops)
        if rungs_st > max_rungs_stopped:
            max_rungs_stopped = rungs_st
        win_pnl = sum(r["net_pnl_usd"] for r in win_slice)
        if win_pnl < worst_win_pnl:
            worst_win_pnl = win_pnl

    if not math.isfinite(worst_win_pnl):
        worst_win_pnl = 0.0

    return CascadeClusteringReport(
        window_hours=win_h,
        total_events=n,
        cluster_count=len(multi_clusters),
        clustered_event_share=round(clustered_events_cnt / float(n), 4),
        max_cluster_events=max_win_events,
        max_simultaneous_stops=max_sim_stops,
        max_coins_stopped_in_window=max_coins_stopped,
        max_rungs_stopped_in_window=max_rungs_stopped,
        worst_cluster_pnl_usd=round(worst_win_pnl, 4),
        multi_wave_stop_risk_flagged=bool(max_sim_stops >= 2 or max_coins_stopped >= 2),
        clusters=multi_clusters,
    )


def compute_reversal_correlation_matrix(
    coin_returns_by_event: Mapping[str, Sequence[float]] | Sequence[Mapping[str, float]] | Any,
    *,
    max_pairwise_corr: float = 0.70,
    base_max_concurrent_coins: int = 3,
) -> ReversalCorrelationReport:
    """Audit Diagnostic 3: Cross-coin correlation during cascade reversals & exposure cap.

    Accepts either:
      * ``Mapping[coin, Sequence[return]]`` (aligned per-event return vectors),
      * ``Sequence[Mapping[coin, return]]`` (list of per-event cross-sectional return dicts), or
      * a pandas-like DataFrame whose columns are coins and rows are cascade events.

    Computes the pairwise Pearson correlation matrix, identifies lockstep pairs with
    ``corr >= max_pairwise_corr``, and derives ``effective_independent_bets``,
    ``recommended_max_concurrent_coins``, and ``recommended_exposure_scale``.
    """
    series_by_coin: dict[str, np.ndarray] = {}
    columns = getattr(coin_returns_by_event, "columns", None)
    if columns is not None and hasattr(coin_returns_by_event, "to_numpy"):
        # DataFrame-like object
        for col in columns:
            c_name = str(col).strip().upper()
            series_by_coin[c_name] = np.asarray(coin_returns_by_event[col], dtype=np.float64)
    elif isinstance(coin_returns_by_event, Mapping):
        for coin_k, seq in coin_returns_by_event.items():
            c_name = str(coin_k).strip().upper()
            series_by_coin[c_name] = np.asarray(list(seq), dtype=np.float64)
    elif isinstance(coin_returns_by_event, Sequence):
        ev_list = list(coin_returns_by_event)
        all_coins = sorted({str(c).strip().upper() for row in ev_list if isinstance(row, Mapping) for c in row.keys()})
        for c_name in all_coins:
            vals = []
            for row in ev_list:
                raw_v = row.get(c_name) if isinstance(row, Mapping) else None
                if raw_v is None and isinstance(row, Mapping):
                    for rk, rv in row.items():
                        if str(rk).strip().upper() == c_name:
                            raw_v = rv
                            break
                vals.append(_finite_f(raw_v, float("nan")))
            series_by_coin[c_name] = np.asarray(vals, dtype=np.float64)
    else:
        raise TypeError("coin_returns_by_event must be a Mapping, Sequence of Mappings, or DataFrame")

    coins = tuple(sorted(series_by_coin.keys()))
    n_coins = len(coins)
    base_cap = max(1, int(base_max_concurrent_coins))
    if n_coins == 0:
        return ReversalCorrelationReport(
            coins=(),
            correlation_matrix={},
            avg_off_diagonal_corr=0.0,
            max_off_diagonal_corr=0.0,
            high_corr_pairs=[],
            effective_independent_bets=0.0,
            recommended_max_concurrent_coins=0,
            recommended_exposure_scale=0.0,
        )

    if n_coins == 1:
        c0 = coins[0]
        return ReversalCorrelationReport(
            coins=coins,
            correlation_matrix={c0: {c0: 1.0}},
            avg_off_diagonal_corr=0.0,
            max_off_diagonal_corr=0.0,
            high_corr_pairs=[],
            effective_independent_bets=1.0,
            recommended_max_concurrent_coins=1,
            recommended_exposure_scale=1.0,
        )

    corr_mat: dict[str, dict[str, float]] = {c: {c2: (1.0 if c == c2 else 0.0) for c2 in coins} for c in coins}
    off_diag: list[float] = []
    high_pairs: list[tuple[str, str, float]] = []
    insufficient_pairs: list[tuple[str, str]] = []

    for i in range(n_coins):
        ci = coins[i]
        xi = series_by_coin[ci]
        for j in range(i + 1, n_coins):
            cj = coins[j]
            xj = series_by_coin[cj]
            m_len = min(len(xi), len(xj))
            if m_len < 2:
                rho = 0.0
                insufficient_pairs.append((ci, cj))
            else:
                a = xi[:m_len]
                b = xj[:m_len]
                mask = np.isfinite(a) & np.isfinite(b)
                if int(np.sum(mask)) < 2:
                    rho = 0.0
                    insufficient_pairs.append((ci, cj))
                else:
                    av = a[mask]
                    bv = b[mask]
                    da = av - float(np.mean(av))
                    db = bv - float(np.mean(bv))
                    denom = math.sqrt(float(np.sum(da * da)) * float(np.sum(db * db)))
                    if denom <= 1e-12:
                        rho = 0.0
                        insufficient_pairs.append((ci, cj))
                    else:
                        rho = max(-1.0, min(1.0, float(np.sum(da * db) / denom)))
            rho_r = round(rho, 4)
            corr_mat[ci][cj] = rho_r
            corr_mat[cj][ci] = rho_r
            off_diag.append(rho)
            if rho >= max_pairwise_corr:
                high_pairs.append((ci, cj, rho_r))

    avg_corr = float(np.mean(off_diag)) if off_diag else 0.0
    max_corr = float(np.max(off_diag)) if off_diag else 0.0
    pos_avg_corr = max(0.0, avg_corr)
    n_eff = float(n_coins) / (1.0 + float(n_coins - 1) * pos_avg_corr)
    n_eff = max(1.0, min(float(n_coins), n_eff))
    rec_max_coins = max(1, min(base_cap, int(math.floor(n_eff + 1e-9))))
    rec_scale = round(min(1.0, n_eff / float(n_coins)), 4)

    return ReversalCorrelationReport(
        coins=coins,
        correlation_matrix=corr_mat,
        avg_off_diagonal_corr=round(avg_corr, 4),
        max_off_diagonal_corr=round(max_corr, 4),
        high_corr_pairs=high_pairs,
        effective_independent_bets=round(n_eff, 4),
        recommended_max_concurrent_coins=rec_max_coins,
        recommended_exposure_scale=rec_scale,
        insufficient_pairs=insufficient_pairs,
        has_incomplete_evidence=bool(insufficient_pairs),
    )


def evaluate_wick_ladder_sandbox(
    trades: Sequence[WickLadderTradeResult | Mapping[str, Any]],
    *,
    coin_returns_by_event: Mapping[str, Sequence[float]] | Sequence[Mapping[str, float]] | Any = None,
    cfg: WickLadderConfig = WickLadderConfig(),
) -> dict[str, Any]:
    """Run all 3 mandatory sandbox audit stress diagnostics while enforcing sandbox isolation."""
    ex_top_k = compute_ex_top_k_cascade_pnl(trades, k=cfg.ex_top_k_default)
    clustering = analyze_cascade_clustering(trades, window_hours=cfg.cluster_window_hours)
    corr_report = (
        compute_reversal_correlation_matrix(
            coin_returns_by_event,
            max_pairwise_corr=cfg.max_pairwise_reversal_corr,
            base_max_concurrent_coins=cfg.max_concurrent_coins,
        )
        if coin_returns_by_event is not None
        else None
    )

    blocking_reasons: list[str] = []
    if not ex_top_k.passes_gate or ex_top_k.is_concentrated_artifact:
        blocking_reasons.append("ex_top_k_concentration_failed")
    if clustering.multi_wave_stop_risk_flagged:
        blocking_reasons.append("multi_wave_cascade_stop_clustering")
    distinct_trade_coins = {
        str(_extract_trade_field(t, "coin", "") or "").strip().upper()
        for t in trades
        if str(_extract_trade_field(t, "coin", "") or "").strip()
    }
    if corr_report is None:
        blocking_reasons.append("missing_cross_coin_reversal_correlation")
    elif (
        (len(distinct_trade_coins) >= 2 and not distinct_trade_coins.issubset(set(corr_report.coins)))
        or corr_report.has_incomplete_evidence
    ):
        blocking_reasons.append("insufficient_cross_coin_reversal_correlation")
    elif corr_report.high_corr_pairs:
        blocking_reasons.append("high_cross_coin_reversal_correlation")

    return {
        "sandbox_only": SANDBOX_ONLY,
        "autopilot_eligible": AUTOPILOT_ELIGIBLE,
        "oos_stress_gates_passed": len(blocking_reasons) == 0,
        "blocking_reasons": blocking_reasons,
        "ex_top_k_report": ex_top_k.to_dict(),
        "clustering_report": clustering.to_dict(),
        "reversal_correlation_report": corr_report.to_dict() if corr_report is not None else None,
    }
