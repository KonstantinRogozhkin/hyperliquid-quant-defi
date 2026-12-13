"""Shared linear exposure checks for signed targets, rounded orders and marked fills."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


@dataclass(frozen=True)
class Neutrality:
    # Limits are fractions of NAV. Each loading maps coin -> factor units per dollar.
    limits: dict[str, float]
    loadings: dict[str, dict[str, float]]

    def coefficient(self, key: str, coin: str) -> float:
        if key == "dollar":
            return 1.0
        return self.loadings.get(key, {}).get(coin, math.nan)

    def check(self, signed: dict[str, float], equity: float) -> dict[str, Any]:
        missing: set[str] = set()
        exposures: dict[str, float] = {}
        breaches = []
        if not math.isfinite(equity) or equity <= 0:
            return {"ok": False, "breaches": ["equity"]}
        for key, limit in self.limits.items():
            total = 0.0
            for coin, amount in signed.items():
                if not amount:
                    continue
                value = self.coefficient(key, coin) * amount
                if math.isfinite(value):
                    total += value
                else:
                    missing.add(coin)
            exposures[key] = total / equity
            if abs(exposures[key]) > limit + 1e-10:
                breaches.append(key)
        return {
            "ok": not (missing or breaches),
            "exposures": exposures,
            "breaches": breaches,
            "missing": sorted(missing),
            "limits": self.limits,
        }

    def trim(
        self,
        planned: dict[str, float],
        frozen: dict[str, float],
        equity: float,
        minimum: float,
    ) -> dict[str, float] | None:
        """Trim only the excess side. Never revive stops, change signs or expand capped legs."""
        out = dict(planned)
        for _ in range(96):
            report = self.check({**out, **frozen}, equity)
            if report["ok"]:
                return out
            if report.get("missing") or "equity" in report["breaches"]:
                return None
            for key in report["breaches"]:
                net = sum(self.coefficient(key, c) * v for c, v in {**out, **frozen}.items() if v)
                excess = abs(net) - self.limits[key] * equity * 0.99
                if excess <= 0:
                    continue
                side = {
                    c: self.coefficient(key, c) * v
                    for c, v in out.items()
                    if v and self.coefficient(key, c) * v * net > 0
                }
                available = abs(sum(side.values()))
                if available < excess - 1e-9 or not available:
                    return None
                ratio = max(0.0, 1 - excess / available)
                for coin in side:
                    new = out[coin] * ratio
                    out[coin] = new if abs(new) >= minimum else 0.0
        return None
