"""Configuration for the CrowdCent ``hyperliquid-ranking`` research and submission pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_CHALLENGE_SLUG",
    "DEFAULT_HL_INFO_URL",
    "CrowdCentConfig",
]

DEFAULT_CHALLENGE_SLUG = "hyperliquid-ranking"
DEFAULT_BASE_URL = "https://crowdcent.com/api"
DEFAULT_HL_INFO_URL = "https://api.hyperliquid.xyz/info"


@dataclass(frozen=True, slots=True)
class CrowdCentConfig:
    """Immutable configuration matching our production XS sleeve feature windows."""

    challenge_slug: str = DEFAULT_CHALLENGE_SLUG
    base_url: str = DEFAULT_BASE_URL
    training_version: str = "3.0"
    cache_dir: Path = Path(".neira/research-cache/crowdcent")
    hypercore_cache_dir: Path = Path(".neira/research-cache/crowdcent/hypercore")
    hl_info_url: str = DEFAULT_HL_INFO_URL

    # Purged walk-forward validation parameters (31d >= 30d target horizon)
    purge_days: int = 31
    n_folds: int = 4
    val_days: int = 120

    # Hourly HyperCore feature windows aligned with live XS sleeves
    nfrc_lookback_hours: int = 720
    nfrc_horizon_hours: int = 8
    vr_lookback_hours: int = 336
    vr_horizons: tuple[int, ...] = (4, 8)
    clv_lookback_hours: int = 336
    us_session_lookback_hours: int = 336
    us_session_start_utc: int = 13
    us_session_end_utc: int = 21
    vol_surge_short_hours: int = 12
    vol_surge_long_hours: int = 168
    funding_shock_short_hours: int = 8
    funding_shock_long_hours: int = 168
    funding_level_lookback_hours: int = 336
    beta_lookback_hours: int = 168
    rvol_lookback_hours: int = 336

    # Ranker ensemble hyperparameters
    ridge_alpha: float = 500.0
    hgb_max_iter: int = 150
    hgb_max_depth: int = 4
    hgb_learning_rate: float = 0.03
    hgb_min_samples_leaf: int = 50
    ridge_weight: float = 0.50
    random_seed: int = 42

    # Submission defaults
    slot: int = 1
    queue_next: bool = True
    is_experimental: bool = False

    # v3 Grandmaster engine defaults
    recency_half_life_days: float = 540.0
    ndcg_tail_power: float = 2.0
    neutralization_prop: float = 0.0
    neutralization_components: int = 12
    cross_horizon_blend: float = 0.20
    use_lag_features: bool = True
    model_preset: str = "grandmaster"
