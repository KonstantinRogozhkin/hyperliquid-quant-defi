"""Read-only Multi-Venue Cross-DEX Paper Tracker v2: Hyperliquid × Lighter × Extended.

Zero orders placed. Tracks real-time funding spread persistence, L2 VWAP execution cost,
dual-leg basis MTM, and cumulative fee-payback across Hyperliquid, Lighter, and Extended.

v2 Guardrails (derived from live Tick #2 diagnostics):
- **Persistence Gate** (`min_persistence_ticks=2`): avoids 1-tick funding spikes (like `NEAR`
  collapsing +25% -> +0.4% in 1.7h) by requiring consecutive qualifying ticks before opening.
- **Tight L2 & Basis Entry Gate** (`max_l2_slip_bps=5.0`, `min_exec_basis_bps=-3.0`): rejects
  thin books (`XMR` 11.6 bps slip / -$14.4 basis swing) and entries already underwater on L2.
- **H1 Basis + Carry Combo** (`combo_min_exec_basis_bps=+8.0`, `combo_min_apr_pct=12.0`):
  lower carry threshold when the *mark-capped* favorable basis already pays round-trip fees +
  slippage. The combo has its own persistence gate (`combo_min_persistence_ticks=2` spaced
  ticks at `combo_min_apr_pct`); set it to 1 to restore same-tick entry.
- **Multi-Venue** (`Lighter` + `Extended`): picks the best risk-adjusted venue per coin.

The implementation lives in ``hl_quant.apps.cross_dex``; this module re-exports its former names.
The package modules call each other directly, so patching a name here only changes what callers
that go through this module see (the CLI's ``cdp.run_cross_dex_paper_tick``), not the tick internals.
"""

from __future__ import annotations

from hl_quant.apps.carry_entry import (
    resolve_soft_persistence_tier0_roe_floor_pct as _resolve_soft_persistence_tier0_roe_floor_pct,  # noqa: F401
)
from hl_quant.apps.cross_dex.config import DEFAULT_TOXIC_BLACKLIST as DEFAULT_TOXIC_BLACKLIST
from hl_quant.apps.cross_dex.config import ENTRY_PROFILE as ENTRY_PROFILE, EXIT_PROFILE as EXIT_PROFILE
from hl_quant.apps.cross_dex.config import NAV_GUARD_CONFIRM_MS as NAV_GUARD_CONFIRM_MS
from hl_quant.apps.cross_dex.config import CrossDexPaperConfig as CrossDexPaperConfig
from hl_quant.apps.cross_dex.market import _bus_enabled as _bus_enabled
from hl_quant.apps.cross_dex.market import fetch_hyperliquid_quotes_with_bus as fetch_hyperliquid_quotes_with_bus
from hl_quant.apps.cross_dex.market import settled_funding_by_position as settled_funding_by_position
from hl_quant.apps.cross_dex.pricing import _compute_one_leg_slip_bps as _compute_one_leg_slip_bps
from hl_quant.apps.cross_dex.pricing import _estimate_exit_cost_usd as _estimate_exit_cost_usd
from hl_quant.apps.cross_dex.pricing import _other_supports_maker_alo as _other_supports_maker_alo
from hl_quant.apps.cross_dex.pricing import _pair_gross_notional_usd as _pair_gross_notional_usd
from hl_quant.apps.cross_dex.pricing import estimate_carry_half_life_hours as estimate_carry_half_life_hours
from hl_quant.apps.cross_dex.reports import format_cross_dex_paper_markdown as format_cross_dex_paper_markdown
from hl_quant.apps.cross_dex.reports import (
    format_cross_dex_paper_telegram_rich_html as format_cross_dex_paper_telegram_rich_html,
)
from hl_quant.apps.cross_dex.state import _expired_ttl_blacklist_symbols as _expired_ttl_blacklist_symbols
from hl_quant.apps.cross_dex.state import _is_underwater_rotatable_pos as _is_underwater_rotatable_pos
from hl_quant.apps.cross_dex.state import _load_or_init_state as _load_or_init_state
from hl_quant.apps.cross_dex.state import _resolve_canonical_blacklist as _resolve_canonical_blacklist
from hl_quant.apps.cross_dex.state import _rotation_excess_carry_usd as _rotation_excess_carry_usd
from hl_quant.apps.cross_dex.state import _sanitize_cross_dex_position as _sanitize_cross_dex_position
from hl_quant.apps.cross_dex.state import _sanitize_streak_val as _sanitize_streak_val
from hl_quant.apps.cross_dex.state import _soft_persistence_env_enabled as _soft_persistence_env_enabled
from hl_quant.apps.cross_dex.tick import run_cross_dex_paper_tick as run_cross_dex_paper_tick
