"""Zero-Beta Statistical Arbitrage Paper Engine (HyperCore Pairs Mean-Reversion).

Orthogonal alpha sleeve (modeled on Neutral Trade's Stat-Arb / Hachiko vaults):
trades cointegrated HyperCore perp pairs using 60-bar log-price ratio rolling z-score,
completely independent of perp funding rates.

The implementation lives in ``hl_quant.apps.stat_arb``; this module re-exports its former names.
The package modules call each other directly, so patching a name here only changes what callers
that go through this module see (the CLI's ``sa.run_stat_arb_paper_tick``), not the tick internals.
"""

from __future__ import annotations

import httpx  # noqa: F401  (tests patch ``sa.httpx.Client``)

from hl_quant.apps.stat_arb.config import COIN_CLUSTERS as COIN_CLUSTERS
from hl_quant.apps.stat_arb.config import DEFAULT_PAIRS as DEFAULT_PAIRS
from hl_quant.apps.stat_arb.config import HIP3_GROWTH_PAIRS as HIP3_GROWTH_PAIRS
from hl_quant.apps.stat_arb.config import HL_INFO_URL as HL_INFO_URL
from hl_quant.apps.stat_arb.config import NAV_GUARD_CONFIRM_MS as NAV_GUARD_CONFIRM_MS
from hl_quant.apps.stat_arb.config import STAT_ARB_V3_BLACKLISTED_PAIRS as STAT_ARB_V3_BLACKLISTED_PAIRS
from hl_quant.apps.stat_arb.config import STAT_ARB_V3_ULTRA_LIQ_PAIRS as STAT_ARB_V3_ULTRA_LIQ_PAIRS
from hl_quant.apps.stat_arb.config import StatArbPaperConfig as StatArbPaperConfig
from hl_quant.apps.stat_arb.config import WAVE2_OOS_PAIRS as WAVE2_OOS_PAIRS
from hl_quant.apps.stat_arb.config import _XSEC_CACHE_SAFE_LOOKBACK_HOURS as _XSEC_CACHE_SAFE_LOOKBACK_HOURS
from hl_quant.apps.stat_arb.config import _f as _f
from hl_quant.apps.stat_arb.config import pair_cluster as pair_cluster
from hl_quant.apps.stat_arb.execution import _blocked_passive_quote as _blocked_passive_quote
from hl_quant.apps.stat_arb.execution import _effective_leg_maker_fee_bps as _effective_leg_maker_fee_bps
from hl_quant.apps.stat_arb.execution import _estimate_l2_book_slippage_bps as _estimate_l2_book_slippage_bps
from hl_quant.apps.stat_arb.execution import _quote_alo_pair_legs as _quote_alo_pair_legs
from hl_quant.apps.stat_arb.market import _fetch_extended_hist_candles as _fetch_extended_hist_candles
from hl_quant.apps.stat_arb.market import _fetch_hourly_closes as _fetch_hourly_closes
from hl_quant.apps.stat_arb.market import _fetch_hourly_closes_by_ts as _fetch_hourly_closes_by_ts
from hl_quant.apps.stat_arb.models import DEFAULT_REVERSION_PROB_MODEL as DEFAULT_REVERSION_PROB_MODEL
from hl_quant.apps.stat_arb.models import MeanReversionProbabilityModel as MeanReversionProbabilityModel
from hl_quant.apps.stat_arb.models import compute_adf_tstat as compute_adf_tstat
from hl_quant.apps.stat_arb.models import compute_btc_vol_regime as compute_btc_vol_regime
from hl_quant.apps.stat_arb.models import compute_hurst_exponent as compute_hurst_exponent
from hl_quant.apps.stat_arb.models import compute_kalman_hedge_ratio as compute_kalman_hedge_ratio
from hl_quant.apps.stat_arb.models import compute_pair_half_life_hours as compute_pair_half_life_hours
from hl_quant.apps.stat_arb.models import compute_pair_prev_zscore as compute_pair_prev_zscore
from hl_quant.apps.stat_arb.models import compute_pair_zscore as compute_pair_zscore
from hl_quant.apps.stat_arb.models import compute_single_leg_breakout_divergence as compute_single_leg_breakout_divergence
from hl_quant.apps.stat_arb.models import compute_spread_vol_jump_ratio as compute_spread_vol_jump_ratio
from hl_quant.apps.stat_arb.models import compute_vol_parity_notional_usd as compute_vol_parity_notional_usd
from hl_quant.apps.stat_arb.models import compute_vol_scaled_slot_scale as compute_vol_scaled_slot_scale
from hl_quant.apps.stat_arb.state import _load_or_init_state as _load_or_init_state
from hl_quant.apps.stat_arb.state import _sanitize_stat_arb_position as _sanitize_stat_arb_position
from hl_quant.apps.stat_arb.tick import _run_stat_arb_paper_tick_locked as _run_stat_arb_paper_tick_locked
from hl_quant.apps.stat_arb.tick import run_stat_arb_paper_tick as run_stat_arb_paper_tick
