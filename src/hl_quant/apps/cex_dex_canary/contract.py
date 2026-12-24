"""Limits of the canary. The file may only tighten the ceilings below; raising one is a reviewed code change."""

from __future__ import annotations

from dataclasses import dataclass, fields
import math
from pathlib import Path
from typing import Any

from hl_quant.common.config_loader import load_yaml_config

DRY_RUN = "dry_run"
VENUE = "bybit"

MAX_CAPITAL_PER_VENUE_USD = 250.0
MAX_LEG_NOTIONAL_USD = 200.0
MAX_PAIRS = 3
MAX_LEVERAGE = 2.0
MAX_DRAWDOWN_PCT = 15.0


class CanaryContractError(ValueError):
    """The limits file cannot be used as written."""


@dataclass(frozen=True, slots=True)
class CanaryContract:
    """Frozen limits of one canary book (one leg on Hyperliquid, the other on Bybit)."""

    mode: str
    allowed_coins: tuple[str, ...]
    capital_per_venue_usd: float = 250.0
    leg_notional_usd: float = 150.0
    max_pairs: int = 3
    max_leverage: float = 2.0
    max_drawdown_pct: float = 15.0
    maker_ttl_s: float = 120.0
    hedge_after_s: float = 10.0
    poll_s: float = 4.0
    max_cross_slip_bps: float = 15.0
    max_signal_age_min: float = 45.0

    def __post_init__(self) -> None:
        def _check(ok: bool, message: str) -> None:
            if not ok:
                raise CanaryContractError(message)

        # There is no other mode: this package has no code that could send an order.
        _check(self.mode == DRY_RUN, f"mode must be {DRY_RUN!r}")
        numbers = [getattr(self, f.name) for f in fields(self) if f.name not in {"mode", "allowed_coins"}]
        _check(
            all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0 for v in numbers),
            "every limit must be a positive finite number",
        )
        _check(bool(self.allowed_coins) and len(set(self.allowed_coins)) == len(self.allowed_coins), "allowed_coins must be unique")
        _check(self.capital_per_venue_usd <= MAX_CAPITAL_PER_VENUE_USD, f"capital_per_venue_usd is above {MAX_CAPITAL_PER_VENUE_USD}")
        _check(self.leg_notional_usd <= MAX_LEG_NOTIONAL_USD, f"leg_notional_usd is above {MAX_LEG_NOTIONAL_USD}")
        _check(isinstance(self.max_pairs, int) and self.max_pairs <= MAX_PAIRS, f"max_pairs is above {MAX_PAIRS}")
        _check(self.max_leverage <= MAX_LEVERAGE, f"max_leverage is above {MAX_LEVERAGE}")
        _check(self.max_drawdown_pct <= MAX_DRAWDOWN_PCT, f"max_drawdown_pct is above {MAX_DRAWDOWN_PCT}")
        _check(self.leg_notional_usd * self.max_pairs <= self.capital_per_venue_usd * self.max_leverage + 1e-9,
               "max_pairs * leg_notional_usd does not fit into capital_per_venue_usd * max_leverage")
        _check(self.hedge_after_s < self.maker_ttl_s, "hedge_after_s must be shorter than maker_ttl_s")

    @property
    def capital_usd(self) -> float:
        return 2.0 * self.capital_per_venue_usd


def load_contract(path: Path) -> CanaryContract:
    doc: dict[str, Any] = dict(load_yaml_config(path))
    unknown = set(doc) - {f.name for f in fields(CanaryContract)}
    if unknown:
        raise CanaryContractError(f"{path.name}: unknown keys {sorted(unknown)}")
    coins = doc.get("allowed_coins")
    if not isinstance(coins, list) or not all(isinstance(c, str) and c for c in coins):
        raise CanaryContractError(f"{path.name}: allowed_coins must be a list of names")
    try:
        return CanaryContract(**{**doc, "allowed_coins": tuple(coins)})
    except TypeError as exc:
        raise CanaryContractError(f"{path.name}: {exc}") from exc
