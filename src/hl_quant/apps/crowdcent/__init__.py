"""CrowdCent ``hyperliquid-ranking`` research, feature engineering, and submission package."""

from hl_quant.apps.crowdcent.client import (
    API_KEY_ENV_VAR,
    CrowdCentAPIError,
    CrowdCentAuthError,
    CrowdCentClient,
    CrowdCentNotFoundError,
)
from hl_quant.apps.crowdcent.config import (
    DEFAULT_BASE_URL,
    DEFAULT_CHALLENGE_SLUG,
    DEFAULT_HL_INFO_URL,
    CrowdCentConfig,
)
from hl_quant.apps.crowdcent.features import (
    HYPERCORE_FEATURE_COLS,
    build_hypercore_feature_panel,
    compute_coin_daily_features,
    fetch_hypercore_candles_1h,
    fetch_hypercore_funding_1h,
    fetch_hypercore_universe_panel,
    rank_normalize_feature_panel,
)
from hl_quant.apps.crowdcent.fund_study import (
    run_meta_model_fund_study,
    simulate_rebalanced_ls_portfolio,
)
from hl_quant.apps.crowdcent.models import (
    CHAMPION_HEAD_WEIGHTS,
    NEURAL_LINEAR_HEAD_WEIGHTS,
    GrandmasterEnsemble,
    augment_v3_lag_features,
    compute_ndcg_tail_weights,
    compute_recency_weights,
    neutralize_predictions,
)
from hl_quant.apps.crowdcent.macro import (
    MACRO_REGIME_COLS,
    build_macro_regime_panel,
    merge_macro_features,
    refresh_macro_caches,
)
from hl_quant.apps.crowdcent.colab_runner import (
    ColabRuntimeConfig,
    partition_slots_for_colab_vms,
    run_daily_multi_slot_colab,
)
from hl_quant.apps.crowdcent.v3_pipeline import (
    build_daily_slot_specs,
    run_daily_multi_slot,
    run_v3_ablation,
    train_and_predict_slot_specs,
)
from hl_quant.apps.crowdcent.v4_ensemble import (
    build_meta_residual_targets,
    compute_v4_champion_blend,
    compute_v4_high_unique_blend,
    fit_predict_macro_blend,
    fit_predict_meta_residual_hgb,
    fit_predict_track_a_v4,
    has_lightgbm,
)
from hl_quant.apps.crowdcent.v5_gpu_models import (
    compute_v5_champion_blend,
    compute_v5_xgb_ndcg_blend,
    fit_predict_xgb_ndcg,
    has_xgboost,
)
from hl_quant.apps.crowdcent.metrics import (
    composite_raw_unique_score,
    evaluate_predictions,
    ndcg_at_k,
    orthogonalize_against_meta,
    spearman_rank_corr,
    top_bottom_spread,
)
from hl_quant.apps.crowdcent.pipeline import (
    RankerEnsemble,
    compute_forward_rank_targets_from_candles,
    make_purged_walkforward_folds,
    rank_normalize_01,
    run_benchmark,
    run_predict_or_submit,
    validate_submission_df,
)

__all__ = [
    "API_KEY_ENV_VAR",
    "CHAMPION_HEAD_WEIGHTS",
    "DEFAULT_BASE_URL",
    "DEFAULT_CHALLENGE_SLUG",
    "DEFAULT_HL_INFO_URL",
    "HYPERCORE_FEATURE_COLS",
    "MACRO_REGIME_COLS",
    "NEURAL_LINEAR_HEAD_WEIGHTS",
    "ColabRuntimeConfig",
    "CrowdCentAPIError",
    "CrowdCentAuthError",
    "CrowdCentClient",
    "CrowdCentConfig",
    "CrowdCentNotFoundError",
    "GrandmasterEnsemble",
    "RankerEnsemble",
    "augment_v3_lag_features",
    "build_daily_slot_specs",
    "build_hypercore_feature_panel",
    "build_macro_regime_panel",
    "build_meta_residual_targets",
    "composite_raw_unique_score",
    "compute_coin_daily_features",
    "compute_forward_rank_targets_from_candles",
    "compute_ndcg_tail_weights",
    "compute_recency_weights",
    "compute_v4_champion_blend",
    "compute_v4_high_unique_blend",
    "compute_v5_champion_blend",
    "compute_v5_xgb_ndcg_blend",
    "evaluate_predictions",
    "fetch_hypercore_candles_1h",
    "fetch_hypercore_funding_1h",
    "fetch_hypercore_universe_panel",
    "fit_predict_macro_blend",
    "fit_predict_meta_residual_hgb",
    "fit_predict_track_a_v4",
    "fit_predict_xgb_ndcg",
    "has_lightgbm",
    "has_xgboost",
    "make_purged_walkforward_folds",
    "merge_macro_features",
    "ndcg_at_k",
    "neutralize_predictions",
    "orthogonalize_against_meta",
    "partition_slots_for_colab_vms",
    "rank_normalize_01",
    "rank_normalize_feature_panel",
    "refresh_macro_caches",
    "run_benchmark",
    "run_daily_multi_slot",
    "run_daily_multi_slot_colab",
    "run_meta_model_fund_study",
    "run_predict_or_submit",
    "run_v3_ablation",
    "simulate_rebalanced_ls_portfolio",
    "spearman_rank_corr",
    "top_bottom_spread",
    "train_and_predict_slot_specs",
    "validate_submission_df",
]
