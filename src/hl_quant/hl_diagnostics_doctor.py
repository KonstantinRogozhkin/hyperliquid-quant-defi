"""Backward-compatible re-export facade for ``hl_quant.diagnostics``.

All implementations now live in cohesive submodules under ``hl_quant.diagnostics``:
- ``hl_quant.diagnostics.standards``: canonical strategy normalization, deploy epochs, capital efficiency, helpers
- ``hl_quant.diagnostics.mm``: ``build_mm_diagnostics_payload``
- ``hl_quant.diagnostics.reconciliation``: ``build_live_reconciliation_bridge_payload``, ``build_doctor_diagnostics_payload``, ``run_diagnostics_doctor``
"""

from __future__ import annotations

from hl_quant.diagnostics.mm import (
    build_mm_diagnostics_payload as build_mm_diagnostics_payload,
)
from hl_quant.diagnostics.reconciliation import (
    build_doctor_diagnostics_payload as build_doctor_diagnostics_payload,
    build_live_reconciliation_bridge_payload as build_live_reconciliation_bridge_payload,
    run_diagnostics_doctor as run_diagnostics_doctor,
)
from hl_quant.diagnostics.standards import (
    CANONICAL_STRATEGY_MAP as CANONICAL_STRATEGY_MAP,
    STRATEGY_MODE_MAP as STRATEGY_MODE_MAP,
    _f as _f,
    _fmt_utc as _fmt_utc,
    _make_check as _make_check,
    _opt_f as _opt_f,
    _parse_utc_to_ms as _parse_utc_to_ms,
    _read_json as _read_json,
    canonical_strategy_id as canonical_strategy_id,
    canonicalize_strategy_id as canonicalize_strategy_id,
    compute_capital_efficiency as compute_capital_efficiency,
    compute_config_hash as compute_config_hash,
    current_build_sha as current_build_sha,
    ensure_deploy_epoch_file as ensure_deploy_epoch_file,
    extract_position_nominal_apr as extract_position_nominal_apr,
    extract_testnet_net_delta_pct as extract_testnet_net_delta_pct,
    resolve_deploy_epoch as resolve_deploy_epoch,
    resolve_tier0_benchmark_apr as resolve_tier0_benchmark_apr,
    resolve_window_cutoff_ms as resolve_window_cutoff_ms,
    stamp_epoch_metadata as stamp_epoch_metadata,
    strategy_mode as strategy_mode,
)

__all__ = [
    "CANONICAL_STRATEGY_MAP",
    "STRATEGY_MODE_MAP",
    "_f",
    "_fmt_utc",
    "_make_check",
    "_opt_f",
    "_parse_utc_to_ms",
    "_read_json",
    "build_doctor_diagnostics_payload",
    "build_live_reconciliation_bridge_payload",
    "build_mm_diagnostics_payload",
    "canonical_strategy_id",
    "canonicalize_strategy_id",
    "compute_capital_efficiency",
    "compute_config_hash",
    "current_build_sha",
    "ensure_deploy_epoch_file",
    "extract_position_nominal_apr",
    "extract_testnet_net_delta_pct",
    "resolve_deploy_epoch",
    "resolve_tier0_benchmark_apr",
    "resolve_window_cutoff_ms",
    "run_diagnostics_doctor",
    "stamp_epoch_metadata",
    "strategy_mode",
]
