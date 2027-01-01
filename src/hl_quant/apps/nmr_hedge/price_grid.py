"""Price grid of the Counter-NMR hedge: the shorts are closed step by step on the way down and refilled on the way back up.

* NMR short: every ``grid_step_log`` the price stands below the price of the first bar takes ``grid_nmr_cut / grid_steps`` off
  the wanted share. A level is left only after a whole step, so a price swinging around one level does not trade.
* Bear CTA short: every ``grid_step_log`` the equal-weight BTC/ETH/SOL index falls below its value at the entry of the episode
  closes ``grid_bear_cut / grid_steps`` of it. A new episode starts a new grid.

It only makes targets smaller: the funding gate, the margin reserve and the caps of ``signals`` have already been applied.
Orders go out at the 4h close with all the others. With ``grid_steps = 0`` nothing changes and nothing is stored.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Mapping

from hl_quant.apps.nmr_hedge.config import BYBIT_RISK_SPECS, MAJOR_ASSETS, NmrHedgeConfig, risk_specs_for_venue
from hl_quant.apps.nmr_hedge.margin import estimate_short_liquidation_price, round_qty_step
from hl_quant.apps.nmr_hedge.signals import SignalDecision

_EPS = 1e-9  # a price exactly on a level has reached it


@dataclass
class PriceGrid:
    """State of both grids between two bars. ``step`` takes a new bar; ``apply`` shrinks targets and never changes the state."""

    cfg: NmrHedgeConfig
    anchor_px: float = 0.0
    nmr_level: int = 0  # whole steps below the anchor, 0..grid_steps
    bear_index: float | None = None  # BTC/ETH/SOL index against the entry of the CTA episode; None = no episode
    marks: dict[str, float] | None = None  # majors at the last bar

    @classmethod
    def from_checkpoint(cls, cfg: NmrHedgeConfig, state: Mapping[str, Any] | None) -> PriceGrid:
        """The grid of a saved book, a new one before its first bar. A running book that lost its grid raises: a new
        anchor would quietly move every level."""
        if cfg.grid_steps <= 0 or not state:
            return cls(cfg)
        raw = state.get("grid")
        if not isinstance(raw, dict):
            raise ValueError(f"Missing or invalid price grid in the checkpoint: {raw!r}")
        try:
            anchor, level = float(raw["anchor_px"]), int(raw["nmr_level"])
            index = None if raw["bear_index"] is None else float(raw["bear_index"])
            marks = {c: float(raw["marks"][c]) for c in MAJOR_ASSETS}
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Missing or invalid price grid in the checkpoint: {raw!r}") from exc
        known = (anchor, *marks.values(), *(() if index is None else (index,)))
        if not all(math.isfinite(v) and v > 0.0 for v in known) or not 0 <= level <= cfg.grid_steps:
            raise ValueError(f"Missing or invalid price grid in the checkpoint: {raw!r}")
        return cls(cfg, anchor, level, index, marks)

    def to_state(self) -> dict[str, Any]:
        """Part of ``state.json``; empty without a grid, so the other books keep their format."""
        if self.cfg.grid_steps <= 0 or self.marks is None:
            return {}
        return {"grid": {"anchor_px": self.anchor_px, "nmr_level": self.nmr_level, "bear_index": self.bear_index, "marks": dict(self.marks)}}

    def step(self, close: Mapping[str, float], decision: SignalDecision, bybit_equity_usd: float) -> SignalDecision:
        """Move both grids to a new bar close and return its targets. Once per bar, bars in their order: the signal of a
        later bar must not open or close an episode of the Bear CTA before the bars in between."""
        self.advance(close)
        short = any(q > 0.0 for q in decision.bear_targets_short_qty.values())
        if not short:
            self.bear_index = None
        elif self.bear_index is None:
            self.bear_index = 1.0
        return self.apply(decision, bybit_equity_usd)

    def advance(self, close: Mapping[str, float]) -> None:
        """Take the prices of a new bar; the part of ``step`` that needs no signal."""
        if self.cfg.grid_steps <= 0:
            return
        if self.marks is None:
            self.anchor_px = float(close["NMR"])
        elif self.bear_index is not None:
            self.bear_index *= sum(float(close[c]) / self.marks[c] for c in MAJOR_ASSETS) / len(MAJOR_ASSETS)
        depth = math.log(self.anchor_px / float(close["NMR"])) / self.cfg.grid_step_log
        if depth >= self.nmr_level + 1 - _EPS:
            self.nmr_level = min(self.cfg.grid_steps, math.floor(depth + _EPS))
        elif depth <= self.nmr_level - 1 + _EPS:
            self.nmr_level = max(0, math.ceil(depth - _EPS))
        self.marks = {c: float(close[c]) for c in MAJOR_ASSETS}

    @property
    def nmr_share(self) -> float:
        return 1.0 - self.cfg.grid_nmr_cut * self.nmr_level / self.cfg.grid_steps

    @property
    def bear_share(self) -> float:
        fallen = -math.log(self.bear_index or 1.0) / self.cfg.grid_step_log
        level = min(self.cfg.grid_steps, max(0, math.floor(fallen + _EPS)))
        return 1.0 - self.cfg.grid_bear_cut * level / self.cfg.grid_steps

    def apply(self, decision: SignalDecision, bybit_equity_usd: float) -> SignalDecision:
        """Targets with the grid as it stands. Changes nothing, so it can be asked at any time."""
        if self.cfg.grid_steps <= 0:
            return decision
        cfg, spec, px = self.cfg, BYBIT_RISK_SPECS["NMR"], decision.nmr_mark_price
        wanted = cfg.nmr_total_tokens * cfg.nmr_base_hedge_ratio * self.nmr_share
        qty = min(decision.nmr_target_short_qty, round_qty_step(wanted, spec.qty_step, spec.min_qty))
        liq_px = estimate_short_liquidation_price(bybit_equity_usd, qty, px, spec.mmr) if qty > 0.0 else None
        specs = risk_specs_for_venue(cfg.bear_cta_venue)
        bear_qty = {
            c: round_qty_step(q * self.bear_share, specs[c].qty_step, specs[c].min_qty) if q > 0.0 else 0.0
            for c, q in decision.bear_targets_short_qty.items()
        }
        return replace(
            decision,
            nmr_target_short_qty=qty,
            nmr_target_notional_usd=qty * px,
            nmr_target_ratio=qty / cfg.nmr_total_tokens if cfg.nmr_total_tokens > 0.0 else 0.0,
            nmr_liq_price_usd=liq_px,
            nmr_squeeze_mult_to_liq=liq_px / px if liq_px is not None and px > 0.0 else None,
            bear_targets_short_qty=bear_qty,
            bear_targets_notional_usd={
                c: usd * bear_qty[c] / decision.bear_targets_short_qty[c] if bear_qty.get(c, 0.0) > 0.0 else 0.0
                for c, usd in decision.bear_targets_notional_usd.items()
            },
        )
