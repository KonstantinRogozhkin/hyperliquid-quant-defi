"""Pure exposure extraction for the 6 shadow orthogonal paper sleeves (v2 package)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import MappingProxyType
from typing import Any

from hl_quant.common.io import read_json_safe
from hl_quant.common.num import as_float

SHADOW_FOLDERS: tuple[tuple[str, str], ...] = (
    ("options_vrp_paper", "hl_options_vrp_paper"),
    ("hip3_tradfi_mm_paper", "hl_hip3_tradfi_mm_paper"),
    ("hip3_equity_rv_paper", "hl_hip3_equity_rv_paper"),
    ("cex_dex_basis_paper", "hl_cex_dex_basis_paper"),
    ("crowding_fade_paper", "hl_crowding_fade_paper"),
    ("hlp_flow_liq_paper", "hl_hlp_flow_liq_paper"),
)
SHADOW_ORTHOGONAL_SLEEVE_FOLDERS: MappingProxyType[str, str] = MappingProxyType(dict(SHADOW_FOLDERS))
SHADOW_ORTHOGONAL_SLEEVES: frozenset[str] = frozenset(SHADOW_ORTHOGONAL_SLEEVE_FOLDERS)


def read_shadow_sleeve_exposures(
    data_root: Path,
    *,
    canon_coin: Callable[[str], str],
    include_hedges: bool = True,
) -> dict[str, dict[str, float]]:
    """Read any present shadow orthogonal ``state.json`` files and return per-USD exposures."""
    docs: dict[str, dict[str, Any]] = {}
    for sid, folder in SHADOW_FOLDERS:
        p = data_root / folder / "state.json"
        if p.is_file():
            d = read_json_safe(p)
            if isinstance(d, dict):
                docs[sid] = d
    return extract_shadow_sleeve_exposures(docs, canon_coin=canon_coin, include_hedges=include_hedges) if docs else {}


def extract_shadow_sleeve_exposures(
    docs_by_sleeve: dict[str, dict[str, Any]],
    *,
    canon_coin: Callable[[str], str],
    include_hedges: bool = True,
) -> dict[str, dict[str, float]]:
    """Convert loaded ``state.json`` docs of orthogonal sleeves into per-USD signed exposures."""
    out: dict[str, dict[str, float]] = {}
    for sid, st in docs_by_sleeve.items():
        if not isinstance(st, dict):
            continue
        eq = as_float(st.get("equity_usd"))
        if eq <= 0.0:
            continue
        inv_eq = 1.0 / eq
        raw: dict[str, float] = {}
        positions = st.get("positions")
        if sid == "options_vrp_paper":
            for pos in positions if isinstance(positions, list) else ():
                if not isinstance(pos, dict):
                    continue
                cn = canon_coin(str(pos.get("underlying") or pos.get("coin") or ""))
                if not cn:
                    continue
                qty = as_float(pos.get("qty"))
                delta = as_float(pos.get("delta"))
                spot = as_float(pos.get("underlying_price"), as_float(pos.get("spot_px")))
                if spot <= 0.0:
                    spot = as_float((st.get("perp_hedges") or {}).get(cn, {}).get("mark_px"))
                if spot > 0.0:
                    raw[cn] = raw.get(cn, 0.0) + qty * delta * spot * inv_eq
            if include_hedges:
                for cn_raw, h in (st.get("perp_hedges") or {}).items():
                    if not isinstance(h, dict):
                        continue
                    cn = canon_coin(str(cn_raw))
                    if cn:
                        raw[cn] = raw.get(cn, 0.0) + as_float(h.get("qty")) * as_float(h.get("mark_px")) * inv_eq
        elif sid == "cex_dex_basis_paper":
            if not include_hedges:
                for pos in positions if isinstance(positions, list) else ():
                    if not isinstance(pos, dict):
                        continue
                    cn = canon_coin(str(pos.get("coin") or ""))
                    if not cn:
                        continue
                    direction = str(pos.get("direction") or "short_hl_long_cex")
                    sgn = -1.0 if direction == "short_hl_long_cex" else 1.0
                    raw[cn] = raw.get(cn, 0.0) + sgn * abs(as_float(pos.get("notional_usd"))) * inv_eq
        elif sid == "hip3_tradfi_mm_paper" and isinstance(positions, dict):
            for cn_raw, pos in positions.items():
                if not isinstance(pos, dict):
                    continue
                cn = canon_coin(str(pos.get("coin") or cn_raw))
                if not cn:
                    continue
                raw[cn] = raw.get(cn, 0.0) + as_float(pos.get("qty")) * as_float(pos.get("mark_px")) * inv_eq
        else:
            for pos in positions if isinstance(positions, list) else ():
                if not isinstance(pos, dict):
                    continue
                cn = canon_coin(str(pos.get("coin") or ""))
                if not cn:
                    continue
                if pos.get("signed_notional_usd") is not None:
                    signed_ntl = as_float(pos.get("signed_notional_usd"))
                else:
                    side = str(pos.get("side") or "").strip().lower()
                    sgn = -1.0 if side in {"short", "sell", "s"} else 1.0
                    signed_ntl = sgn * abs(as_float(pos.get("notional_usd")))
                raw[cn] = raw.get(cn, 0.0) + signed_ntl * inv_eq
        cleaned = {c: v for c, v in raw.items() if abs(v) > 1e-9}
        if cleaned:
            out[sid] = cleaned
    return out
