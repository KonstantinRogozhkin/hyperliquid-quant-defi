"""Stops and soft trims of one XS meta-combiner book between two hourly batches."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from hl_quant.hl_xs_meta_combiner import XS_SLEEVE_SPECS, _build_sleeve_configs
from hl_quant.hl_xsec_alpha_paper import HL_INFO_URL, run_xsec_alpha_paper_tick


def run_sleeve_exit_only(
    client: httpx.Client | None,
    *,
    data_root: Path,
    sleeve_id: str,
    realistic_alo_fill: bool = False,
    now_ms: int | None = None,
    live_ctxs: dict[str, dict[str, Any]] | None = None,
    candles_by_coin: dict[str, list[dict[str, Any]]] | None = None,
    funding_by_coin: dict[str, list[dict[str, Any]]] | None = None,
    info_url: str = HL_INFO_URL,
) -> dict[str, Any]:
    """Run one combiner book's exit-only tick (what the live stop watch starts on a breach).

    The book keeps the exact config the combiner gives it: a tick under any other config would open a
    new config epoch, which forces a rebalance and clears the stop cooldowns. The telemetry of the last
    full batch is left as it is. The promoted pool is refused: any tick of it evaluates every model.
    """
    specs = {spec[0]: spec for spec in XS_SLEEVE_SPECS}
    if sleeve_id not in specs:
        raise ValueError(f"{sleeve_id!r} has no exit-only stop tick; expected one of {sorted(specs)}")
    spec = specs[sleeve_id]
    return run_xsec_alpha_paper_tick(
        client,
        state_dir=data_root / spec[1],
        cfg=_build_sleeve_configs(None, specs=(spec,), realistic_alo_fill=realistic_alo_fill)[sleeve_id],
        now_ms=now_ms,
        live_ctxs=live_ctxs,
        candles_by_coin=candles_by_coin,
        funding_by_coin=funding_by_coin,
        exit_only=True,
        info_url=info_url,
    )
