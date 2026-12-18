"""Read-only HIP-3 Cross-Builder Paper Tracker with Split-Margin & Oracle-Divergence Guardrails.

Zero orders placed. Tracks live dual-leg HIP-3 builder-perp arbitrage (`xyz` × `io` × `para`)
on HyperCore L1 with realistic execution accounting:
- **Zero-Bridge, Builder-Specific Fees:** uses live per-builder `est_taker_fee_bps` (or maker)
  derived from `growthMode` and `deployerFeeScale` (e.g. `1.8 bps` entry / `3.6 bps` RT taker
  when both legs are in Growth Mode).
- **Split-Margin Accounting:** each HIP-3 builder DEX clears and margins independently (no
  cross-DEX netting), so each pair locks `2 * leg_notional / per_leg_leverage` margin.
- **Oracle-Divergence & Persistence Guards:** refuses entries with `oracle_risk_warning` or
  `oracle_divergence_bps > max_oracle_div_bps`, requires `clean_streak >= min_clean_streak`
  (unchanged legs, no gaps), and emergency-exits if deployer oracles decouple beyond
  `exit_oracle_div_bps`.
- **Isolated-Market Sizing Discipline:** halves notional (`isolated_slot_scale = 0.5`) on
  `onlyIsolated` builder legs (or skips them entirely when `allow_only_isolated=False`).

The implementation lives in ``hl_quant.apps.hip3``; this module re-exports its former names.
The package modules call each other directly, so patching a name here only changes what callers
that go through this module see (the CLI's ``hp.run_hip3_paper_tick``), not the tick internals.
"""

from __future__ import annotations

from hl_quant import hl_hip3_builder_arb as hip3  # noqa: F401  (tests patch ``hp.hip3.*``)
from hl_quant.apps.hip3.config import ENTRY_PROFILE as ENTRY_PROFILE, EXIT_PROFILE as EXIT_PROFILE
from hl_quant.apps.hip3.config import Hip3PaperConfig as Hip3PaperConfig
from hl_quant.apps.hip3.config import NAV_GUARD_CONFIRM_MS as NAV_GUARD_CONFIRM_MS
from hl_quant.apps.hip3.market import settled_funding_by_position as settled_funding_by_position
from hl_quant.apps.hip3.pricing import _book_half_spread_bps as _book_half_spread_bps
from hl_quant.apps.hip3.pricing import _effective_hip3_oracle_caps as _effective_hip3_oracle_caps
from hl_quant.apps.hip3.pricing import _is_oracle_median_blocked as _is_oracle_median_blocked
from hl_quant.apps.hip3.pricing import _is_rfq_venue_market as _is_rfq_venue_market
from hl_quant.apps.hip3.pricing import _leg_fee_bps as _leg_fee_bps
from hl_quant.apps.hip3.pricing import _leg_rfq_vwap_slip_bps as _leg_rfq_vwap_slip_bps
from hl_quant.apps.hip3.pricing import _pair_gross_notional_usd as _pair_gross_notional_usd
from hl_quant.apps.hip3.pricing import _pos_has_rfq_leg as _pos_has_rfq_leg
from hl_quant.apps.hip3.pricing import estimate_carry_half_life_hours as estimate_carry_half_life_hours
from hl_quant.apps.hip3.reports import format_hip3_paper_markdown as format_hip3_paper_markdown
from hl_quant.apps.hip3.reports import format_hip3_paper_telegram_rich_html as format_hip3_paper_telegram_rich_html
from hl_quant.apps.hip3.state import PROTECTIVE_EXIT_REASONS as PROTECTIVE_EXIT_REASONS
from hl_quant.apps.hip3.state import _active_protective_blocks as _active_protective_blocks
from hl_quant.apps.hip3.state import _advance_basis_widen as _advance_basis_widen
from hl_quant.apps.hip3.state import _load_external_clean_streaks as _load_external_clean_streaks
from hl_quant.apps.hip3.state import _load_or_init_state as _load_or_init_state
from hl_quant.apps.hip3.state import _resolve_hip3_data_root as _resolve_hip3_data_root
from hl_quant.apps.hip3.state import _sanitize_hip3_position as _sanitize_hip3_position
from hl_quant.apps.hip3.state import _sanitize_streak_val as _sanitize_streak_val
from hl_quant.apps.hip3.state import _soft_persistence_env_enabled as _soft_persistence_env_enabled
from hl_quant.apps.hip3.tick import run_hip3_paper_tick as run_hip3_paper_tick
