"""Read-only Hyperliquid Micro-Alpha Paper Sleeve (:00 Settlement + H2 Liq-Wall Bounce).

Zero orders placed. Consumes ``hl_liq_funding/latest.json`` or
``hl_liq_funding_alpha/snapshot.json`` (or an in-memory
``LiquidationAndFundingAlphaSnapshot`` / dict) and simulates two orthogonal micro-sleeves:

1. **``:00`` Hourly Funding Settlement Sleeve**:
   Filters strictly to liquid coins (``open_interest_usd >= $10M``) with positive
   5-minute settlement capture (``net_capture_5m_bps >= 5.0``) and simulates passive
   ALO round-trip capture with maker fees.
2. **``H2`` Liquidation-Wall Bounce Sleeve**:
   Detects asymmetric liquidation clusters (``>= $25M`` wall within ``3%`` of mark)
   and simulates deep passive ALO bounce orders placed ``-1.5%..-3.5%`` beyond the
   wall with tight take-profit / stop-loss.

Includes atomic ``state.json`` / ``ticks.parquet`` / ``trades.parquet`` persistence,
idempotent hourly clock, bounded NAV sanity guard, and standardized ``summary`` dict.

The implementation lives in ``hl_quant.apps.micro_alpha``; this module re-exports its former names.
The package modules call each other directly, so patching a name here does not reach the tick internals:
tests replace a name everywhere with ``tests.micro_alpha_patching.patch_micro_alpha``.
"""

from __future__ import annotations

from hl_quant.apps.micro_alpha.accounting import _compute_locked_margin_usd as _compute_locked_margin_usd
from hl_quant.apps.micro_alpha.accounting import _f as _f
from hl_quant.apps.micro_alpha.accounting import _int_safe as _int_safe
from hl_quant.apps.micro_alpha.accounting import _opt_f as _opt_f
from hl_quant.apps.micro_alpha.accounting import _resolve_reserve_sweep_config as _resolve_reserve_sweep_config
from hl_quant.apps.micro_alpha.accounting import _update_dd_and_leverage as _update_dd_and_leverage
from hl_quant.apps.micro_alpha.accounting import build_summary as build_summary
from hl_quant.apps.micro_alpha.accounting import compute_sharpe_ex_outliers as compute_sharpe_ex_outliers
from hl_quant.apps.micro_alpha.bounce import detect_h2_bounce_setup as detect_h2_bounce_setup
from hl_quant.apps.micro_alpha.config import FILL_ACTIONS as FILL_ACTIONS
from hl_quant.apps.micro_alpha.config import HOURS_PER_YEAR as HOURS_PER_YEAR
from hl_quant.apps.micro_alpha.config import MicroAlphaPaperConfig as MicroAlphaPaperConfig
from hl_quant.apps.micro_alpha.config import NAV_GUARD_CONFIRM_MS as NAV_GUARD_CONFIRM_MS
from hl_quant.apps.micro_alpha.config import _adaptive_l2_clip_env_enabled as _adaptive_l2_clip_env_enabled
from hl_quant.apps.micro_alpha.l2_depth import _compute_l2_book_slip_bps as _compute_l2_book_slip_bps
from hl_quant.apps.micro_alpha.l2_depth import _extract_l2_levels as _extract_l2_levels
from hl_quant.apps.micro_alpha.l2_depth import _find_adaptive_l2_clip as _find_adaptive_l2_clip
from hl_quant.apps.micro_alpha.reports import format_micro_alpha_paper_markdown as format_micro_alpha_paper_markdown
from hl_quant.apps.micro_alpha.reports import format_micro_alpha_paper_telegram_rich_html as format_micro_alpha_paper_telegram_rich_html
from hl_quant.apps.micro_alpha.snapshot import _load_onchain_h2_clusters as _load_onchain_h2_clusters
from hl_quant.apps.micro_alpha.snapshot import _load_snapshot as _load_snapshot
from hl_quant.apps.micro_alpha.snapshot import _to_dict as _to_dict
from hl_quant.apps.micro_alpha.snapshot import default_snapshot_candidates as default_snapshot_candidates
from hl_quant.apps.micro_alpha.state import _load_or_init_state as _load_or_init_state
from hl_quant.apps.micro_alpha.state import _sanitize_bounce_position as _sanitize_bounce_position
from hl_quant.apps.micro_alpha.state import _sanitize_settlement_position as _sanitize_settlement_position
from hl_quant.apps.micro_alpha.tick import run_micro_alpha_paper_tick as run_micro_alpha_paper_tick
from hl_quant.apps.micro_alpha.volatility import compute_beta_and_residual_vol_18m_bps as compute_beta_and_residual_vol_18m_bps
from hl_quant.apps.micro_alpha.volatility import compute_settlement_residual_vol_scale as compute_settlement_residual_vol_scale
