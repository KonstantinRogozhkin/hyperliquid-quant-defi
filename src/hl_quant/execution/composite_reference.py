"""Build the exact XS composite before filtering. Capture components from the same reads."""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path

from hl_quant.risk.precision import _safe_finite_float

Reader = Callable[[Path], dict[str, float]]


def combine_components(
    tokens: set[str],
    *,
    xs_meta_combiner_state_json: Path | None,
    xs_funding_shock_state_json: Path | None,
    xs_funding_vr_state_json: Path | None,
    micro_alpha_state_json: Path | None,
    xs_funding_shock_state_to_target_weights: Reader,
    xs_funding_vr_state_to_target_weights: Reader,
    micro_alpha_state_to_target_weights: Reader,
    component_trace: dict[str, dict[str, float]] | None,
) -> dict[str, float]:
    """Meta replaces the two XS books when valid. Never infer its internal split."""
    xs_components: list[dict[str, float]] = []
    used_meta_combiner = False
    if (
        "xs_funding_shock" in tokens
        and "xs_funding_vr" in tokens
        and xs_meta_combiner_state_json is not None
        and xs_meta_combiner_state_json.is_file()
    ):
        try:
            mc_doc = json.loads(xs_meta_combiner_state_json.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            mc_doc = None
        if isinstance(mc_doc, dict) and isinstance(mc_doc.get("active_core_target_weights"), dict):
            mc_w = {
                str(c).strip(): _safe_finite_float(v, 0.0)
                for c, v in mc_doc["active_core_target_weights"].items()
                if str(c).strip() and abs(_safe_finite_float(v, 0.0)) >= 1e-4
            }
            if mc_w:
                if component_trace is not None:
                    component_trace["xs_meta_combiner"] = dict(mc_w)
                xs_components.append(mc_w)
                used_meta_combiner = True

    if not used_meta_combiner:
        if "xs_funding_shock" in tokens and xs_funding_shock_state_json is not None:
            w_fshock = xs_funding_shock_state_to_target_weights(xs_funding_shock_state_json)
            if component_trace is not None:
                component_trace["xs_funding_shock"] = dict(w_fshock)
            if w_fshock:
                xs_components.append(w_fshock)
        if "xs_funding_vr" in tokens and xs_funding_vr_state_json is not None:
            w_fvr = xs_funding_vr_state_to_target_weights(xs_funding_vr_state_json)
            if component_trace is not None:
                component_trace["xs_funding_vr"] = dict(w_fvr)
            if w_fvr:
                xs_components.append(w_fvr)

    combined: dict[str, float] = {}
    if xs_components:
        xs_scale = 1.0 / float(len(xs_components))
        for comp in xs_components:
            for coin, w in comp.items():
                combined[coin] = combined.get(coin, 0.0) + w * xs_scale

    if "micro_alpha" in tokens and micro_alpha_state_json is not None:
        micro_weights = micro_alpha_state_to_target_weights(micro_alpha_state_json)
        if component_trace is not None:
            component_trace["micro_alpha"] = dict(micro_weights)
        for coin, w in micro_weights.items():
            combined[coin] = combined.get(coin, 0.0) + w
    return combined
