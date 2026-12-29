"""Isolated V6 arms. Existing risk slots keep their look-through, netting and marking rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hl_quant.autopilot.portfolios.allocators import VolTargetSharpePolicy
from hl_quant.autopilot.risk_budget import RESERVE
from hl_quant.common.v6_books import BASIS, CLV, SHOCK, VR


@dataclass(frozen=True)
class V6Policy(VolTargetSharpePolicy):
    arm: str = ""

    def quarantined_sleeves(self) -> frozenset[str]:
        blocked = super().quarantined_sleeves()
        if self.arm in ("D", "E"):
            blocked = blocked - {BASIS}
        return blocked | {SHOCK} if self.arm in ("B", "D") else blocked

    def allocate(
        self, sleeves: dict[str, dict[str, Any]], base: dict[str, float], **kwargs: Any
    ) -> tuple[dict[str, float], dict[str, Any]]:
        out, record = super().allocate(sleeves, base, **kwargs)
        if self.arm == "B":
            # Keep V5's sizing before removing Shock, so the freed budget stays in reserve.
            out[SHOCK] = 0.0
            exposures = kwargs.get("xs_exposures") or {}
            vr = exposures.get(VR, {})
            clv = exposures.get(CLV, {})
            gross = sum(abs(x) for x in clv.values()) * out.get(CLV, 0.0)
            shared = sum(
                min(abs(x) * out.get(CLV, 0.0), abs(vr[c]) * out.get(VR, 0.0))
                for c, x in clv.items()
                if x * vr.get(c, 0.0) > 0
            )
            if gross > 0:
                out[CLV] *= max(0.0, 1.0 - shared / gross)
            record["same_side_overlap"] = shared
            if self.limit_holdings_vol and kwargs.get("coin_risk") is not None:
                record["holdings_vol"] = self._limit_holdings_vol(out, exposures, kwargs["coin_risk"])
        if self.arm in ("D", "E"):
            # Depth is checked for a full child book. Never size the copy above the test clip.
            out[BASIS] = min(out.get(BASIS, 0.0), 0.05)
        out[RESERVE] = max(0.0, 1.0 - sum(v for k, v in out.items() if k != RESERVE))
        record["weights"] = {k: round(v, 6) for k, v in sorted(out.items()) if v > 0}
        return out, record
