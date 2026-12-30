"""Pair-level execution state (unhedged TTL, residual risk) and the paper / live pairing audit."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
import json
import logging
import math
from pathlib import Path
from typing import Any

from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import strict_float
from hl_quant.execution.testnet.parse import opt_float
from hl_quant.log_safety import safe_exc_summary

# Log records keep the name of the entry point, as before the split.
_logger = logging.getLogger("hl_quant.hl_testnet_executor")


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
            w = opt_float(raw_w)
            if w is None:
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
        px = strict_float(raw)
    except (TypeError, ValueError):
        return None
    return px if (math.isfinite(px) and px > 0.0) else None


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
                    wv = opt_float(w_raw)
                    if wv is None:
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
            v = opt_float(raw_v)
            if v is None:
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
        raw_pairs = dict_or_empty(data.get("pairs"))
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
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                _logger.warning(
                    "pair_execution_state_load_failed path=%s; starting from an empty controller: %s",
                    path,
                    safe_exc_summary(exc),
                )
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
        v = opt_float(raw_v)
        if v is None:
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
