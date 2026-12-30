"""Paper sleeves with their own signal: stat-arb pairs, micro-alpha, listings, options and event books."""

from __future__ import annotations

from hl_quant.common.env import micro_alpha_adaptive_l2_clip
from hl_quant.scheduling.argv import env_optional, env_toggle, flag_if, paper, param_flags, telegram
from hl_quant.scheduling.jobs.definition import JobDef

METAMODEL_PAPER = JobDef(
    name="metamodel_paper",
    description="HL x Bybit Metamodel L2 Paper Tick (4h :05, opt-in via HL_ENABLE_METAMODEL_PAPER)",
    cron="5 */4 * * *",
    timeout_s=360,
    readonly=True,
    bootstrap=False,
    gate="metamodel",
    script="scripts/analytics/run_hl_metamodel_paper_tick.py",
    args=(
        "--state-dir",
        paper("hl_metamodel"),
        "--attribution-json",
        paper("hl_testnet_attribution/attribution.json"),
        param_flags(("--max-coins", "HL_PAPER_MAX_COINS")),
        telegram(),
    ),
)


STAT_ARB_PAPER = JobDef(
    name="stat_arb_paper",
    description="Zero-Beta HyperCore Pairs Mean-Reversion Stat-Arb Paper Tick (hourly :29)",
    cron="29 * * * *",
    timeout_s=120,
    readonly=True,
    bootstrap=True,
    gate="always",
    ledger_lock_name="stat_arb_paper",
    script="scripts/analytics/run_hl_stat_arb_paper_tick.py",
    args=(
        "--state-dir",
        paper("hl_stat_arb_paper"),
        param_flags(
            ("--entry-z", "HL_STAT_ARB_ENTRY_Z"),
            ("--stop-z", "HL_STAT_ARB_STOP_Z"),
            ("--min-stop-z-distance", "HL_STAT_ARB_MIN_STOP_Z_DISTANCE"),
            ("--max-slots", "HL_STAT_ARB_MAX_SLOTS"),
            ("--max-pairs-per-cluster", "HL_STAT_ARB_MAX_PAIRS_PER_CLUSTER"),
            ("--max-pairs-per-coin", "HL_STAT_ARB_MAX_PAIRS_PER_COIN"),
            ("--per-leg-leverage", "HL_STAT_ARB_PER_LEG_LEVERAGE"),
            ("--slot-equity-frac", "HL_STAT_ARB_SLOT_EQUITY_FRAC"),
            ("--max-vol-scale", "HL_STAT_ARB_MAX_VOL_SCALE"),
            ("--time-stop-half-life-mult", "HL_STAT_ARB_TIME_STOP_HL_MULT"),
            ("--blacklisted-pairs", "HL_STAT_ARB_BLACKLISTED_PAIRS"),
            ("--extra-pairs", "HL_STAT_ARB_EXTRA_PAIRS"),
        ),
        "--enable-vol-normalized-drift-filter",
        param_flags(
            ("--max-drift-divergence-z", "HL_STAT_ARB_MAX_DRIFT_Z"),
            ("--mfe-trailing-stop-vol-mult", "HL_STAT_ARB_MFE_TRAIL_VOL_MULT"),
            ("--pos-funding-apr-thresh", "HL_STAT_ARB_POS_FUNDING_APR_THRESH"),
            ("--pos-funding-exit-z", "HL_STAT_ARB_POS_FUNDING_EXIT_Z"),
            ("--min-pair-oi-usd", "HL_STAT_ARB_MIN_PAIR_OI_USD"),
            ("--max-pair-impact-spread-bps", "HL_STAT_ARB_MAX_PAIR_IMPACT_SPREAD_BPS"),
        ),
        "--enable-realistic-alo-slippage",
        param_flags(
            ("--max-entry-z-accel", "HL_STAT_ARB_MAX_ENTRY_Z_ACCEL"),
            ("--max-adverse-funding-apr-pct", "HL_STAT_ARB_MAX_ADVERSE_FUNDING_APR_PCT"),
            ("--stationarity-lookback-bars", "HL_STAT_ARB_STATIONARITY_LOOKBACK_BARS"),
            ("--target-risk-usd", "HL_STAT_ARB_TARGET_RISK_USD"),
            ("--treasury-margin-buffer-share", "HL_STAT_ARB_TREASURY_MARGIN_BUFFER_SHARE"),
            ("--min-cash-buffer-share", "HL_STAT_ARB_MIN_CASH_BUFFER_SHARE"),
        ),
        env_optional("--stationarity-min-reversion-prob", "HL_STAT_ARB_STATIONARITY_MIN_REV_PROB"),
        env_optional("--max-loss-bps", "HL_STAT_ARB_MAX_LOSS_BPS"),
        env_optional("--max-loss-spread-vol-mult", "HL_STAT_ARB_MAX_LOSS_VOL_MULT"),
        env_optional("--max-loss-vol-cap-bps", "HL_STAT_ARB_MAX_LOSS_VOL_CAP_BPS"),
        env_toggle(
            "HL_STAT_ARB_VOL_ADAPTIVE_ENTRY_Z",
            True,
            "--enable-vol-adaptive-entry-z",
            "--no-enable-vol-adaptive-entry-z",
        ),
        env_toggle(
            "HL_STAT_ARB_ENABLE_ADAPTIVE_HL_EXIT", True, "--enable-adaptive-hl-exit", "--no-enable-adaptive-hl-exit"
        ),
        env_toggle(
            "HL_STAT_ARB_USE_V3_UNIVERSE", True, "--use-v3-ultra-liq-universe", "--no-use-v3-ultra-liq-universe"
        ),
        env_toggle(
            "HL_STAT_ARB_ENABLE_MFE_PARTIAL_TP", False, "--enable-mfe-partial-tp", "--no-enable-mfe-partial-tp"
        ),
        env_toggle(
            "HL_STAT_ARB_ENABLE_PROB_MODEL",
            True,
            "--enable-reversion-prob-model",
            "--no-enable-reversion-prob-model",
        ),
        env_toggle(
            "HL_STAT_ARB_ENABLE_HIP3_GROWTH", False, "--enable-hip3-growth-pairs", "--no-enable-hip3-growth-pairs"
        ),
        env_toggle(
            "HL_STAT_ARB_REQUIRE_NON_NEG_FUNDING", False, "--require-non-negative-funding", "--allow-negative-funding"
        ),
    ),
)


STAT_ARB_EXIT_MONITOR = JobDef(
    name="stat_arb_exit_monitor",
    description="Fast 15m Stat-Arb --exit-only MFE Partial-TP & Stop Monitor (:14, :44, :59)",
    cron="14,44,59 * * * *",
    timeout_s=90,
    readonly=True,
    bootstrap=False,
    gate="always",
    ledger_lock_name="stat_arb_paper",
    plane="execution",
    script="scripts/analytics/run_hl_stat_arb_paper_tick.py",
    args=(*STAT_ARB_PAPER.args, "--exit-only"),
)


MICRO_ALPHA_PAPER = JobDef(
    name="micro_alpha_paper",
    description=":00 Settlement (:56:30 pre-settlement entry -> :01/:05/:15:00 intrahour SL/close, BTC/ETH beta-hedged) & H2 Liq-Wall Bounce (:56:30,:01:00,:05:00,:15:00)",
    cron="1,5,15,56 * * * *",
    timeout_s=120,
    readonly=True,
    bootstrap=True,
    gate="always",
    minute_seconds=((1, 0), (5, 0), (15, 0), (56, 30)),
    minute_max_catchup_lag_s=((56, 180), (1, 90), (5, 90)),
    plane="execution",
    script="scripts/analytics/run_hl_micro_alpha_paper_tick.py",
    args=(
        "--state-dir",
        paper("hl_micro_alpha_paper"),
        "--snapshot-path",
        paper("hl_liq_funding_alpha/snapshot.json"),
        param_flags(
            ("--settlement-slot-notional-usd", "HL_MICRO_ALPHA_SLOT_USD"),
            ("--settlement-target-residual-vol-18m-bps", "HL_MICRO_ALPHA_TARGET_RVOL_BPS"),
            ("--settlement-tier2-slot-scale", "HL_MICRO_ALPHA_TIER2_SCALE"),
            ("--settlement-alo-rt-cost-bps", "HL_MICRO_ALPHA_ALO_RT_COST_BPS"),
            ("--settlement-min-pos-apr-pct", "HL_MICRO_ALPHA_MIN_POS_APR_PCT"),
            ("--settlement-min-net-funding-bps", "HL_MICRO_ALPHA_MIN_NET_FUNDING_BPS"),
            ("--settlement-stop-loss-rvol-mult", "HL_MICRO_ALPHA_STOP_LOSS_RVOL_MULT"),
            ("--settlement-min-post-hour-close-minutes", "HL_MICRO_ALPHA_MIN_POST_HOUR_CLOSE_MIN"),
            ("--settlement-max-spread-bps", "HL_MICRO_ALPHA_MAX_SPREAD_BPS"),
            ("--settlement-spread-ev-mult", "HL_MICRO_ALPHA_SPREAD_EV_MULT"),
            ("--h2-min-wall-usd", "HL_MICRO_ALPHA_H2_MIN_WALL_USD"),
            ("--h2-max-wall-dist-pct", "HL_MICRO_ALPHA_H2_MAX_WALL_DIST_PCT"),
        ),
        "--onchain-snapshot-path",
        paper("hl_onchain_events/latest_snapshot.json"),
        "--enforce-entry-window",
        env_toggle(
            "HL_MICRO_ALPHA_OI_SCALED_CLIP_GATE", True, "--oi-scaled-clip-gate", "--no-oi-scaled-clip-gate"
        ),
        flag_if(
            lambda: micro_alpha_adaptive_l2_clip(default=True), "--adaptive-l2-clip", "--no-adaptive-l2-clip"
        ),
        param_flags(
            ("--min-adaptive-clip-usd", "HL_MICRO_ALPHA_MIN_ADAPTIVE_CLIP_USD"),
            ("--min-adaptive-clip-scale", "HL_MICRO_ALPHA_MIN_ADAPTIVE_CLIP_SCALE"),
        ),
        "--maker-alo",
        env_toggle(
            "HL_MICRO_ALPHA_ECONOMIC_SPREAD_GATE", True, "--economic-spread-gate", "--no-economic-spread-gate"
        ),
        env_toggle(
            "HL_MICRO_ALPHA_POSITIVE_ONLY",
            True,
            "--settlement-short-positive-funding-only",
            "--allow-negative-funding-settlement",
        ),
        env_toggle("HL_MICRO_ALPHA_H2_BOUNCE_ENABLED", False, "--h2-bounce-enabled", "--no-h2-bounce-enabled"),
    ),
)


LISTING_SHORT_PAPER = JobDef(
    name="listing_short_paper",
    description="New-Listing Short Paper Sleeve (BTC-beta 1.5 hedged, >=$20M day-0..1 volume gate, hourly :38)",
    cron="38 * * * *",
    timeout_s=180,
    readonly=True,
    bootstrap=True,
    gate="always",
    ledger_lock_name="listing_short_paper",
    script="scripts/analytics/run_hl_listing_short_paper_tick.py",
    args=(
        "--state-dir",
        paper("hl_listing_short_paper"),
        "--report-path",
        paper("hl_listing_short_paper/report.md"),
        param_flags(
            ("--slot-notional-frac", "HL_LISTING_SHORT_SLOT_FRAC"),
            ("--max-slots", "HL_LISTING_SHORT_MAX_SLOTS"),
            ("--btc-hedge-beta", "HL_LISTING_SHORT_BTC_BETA"),
            ("--min-first-days-volume-usd", "HL_LISTING_SHORT_MIN_VOL_USD"),
            ("--stop-slippage-bps", "HL_LISTING_SHORT_STOP_SLIPPAGE_BPS"),
            ("--intrahour-candle-interval", "HL_LISTING_SHORT_STOP_INTERVAL"),
            ("--max-missing-ticks", "HL_LISTING_SHORT_MAX_MISSING_TICKS"),
            ("--missing-market-adverse-haircut-pct", "HL_LISTING_SHORT_MISSING_HAIRCUT_PCT"),
        ),
        env_toggle(
            "HL_LISTING_SHORT_INTRAHOUR_HIGH_STOP",
            True,
            "--use-intrahour-high-stop",
            "--no-intrahour-high-stop",
            strict=True,
        ),
        env_toggle("HL_LISTING_SHORT_IDLE_SWEEP", True, "--enable-idle-cash-sweep"),
    ),
)


OPTIONS_VRP_PAPER = JobDef(
    name="options_vrp_paper",
    description="Hourly delta-hedged short-dated BTC/ETH options VRP paper sleeve (Xanthas model, :21)",
    cron="21 * * * *",
    timeout_s=300,
    readonly=True,
    bootstrap=False,
    gate="always",
    script="scripts/analytics/run_hl_options_vrp_paper_tick.py",
    args=(
        "--state-dir",
        paper("hl_options_vrp_paper"),
    ),
)


HIP3_EQUITY_RV_PAPER = JobDef(
    name="hip3_equity_rv_paper",
    description="Hourly HIP-3 equity/RWA sector-neutral relative-value dispersion sleeve (:33)",
    cron="33 * * * *",
    timeout_s=180,
    readonly=True,
    bootstrap=False,
    gate="always",
    script="scripts/analytics/run_hl_hip3_equity_rv_paper_tick.py",
    args=(
        "--state-dir",
        paper("hl_hip3_equity_rv_paper"),
    ),
)


CROWDING_FADE_PAPER = JobDef(
    name="crowding_fade_paper",
    description="Hourly Hyperliquid positioning crowding-fade dollar-neutral sleeve (:43)",
    cron="43 * * * *",
    timeout_s=120,
    readonly=True,
    bootstrap=False,
    gate="always",
    script="scripts/analytics/run_hl_crowding_fade_paper_tick.py",
    args=(
        "--state-dir",
        paper("hl_crowding_fade_paper"),
    ),
)


HLP_FLOW_LIQ_PAPER = JobDef(
    name="hlp_flow_liq_paper",
    description="Hourly HLP inventory skew & whale liq-wall magnet sleeve (:48)",
    cron="48 * * * *",
    timeout_s=120,
    readonly=True,
    bootstrap=False,
    gate="always",
    script="scripts/analytics/run_hl_hlp_flow_liq_paper_tick.py",
    args=(
        "--state-dir",
        paper("hl_hlp_flow_liq_paper"),
        "--onchain-path",
        paper("hl_onchain_events/latest_snapshot.json"),
        "--hlp-hedge-path",
        paper("hl_hlp_hedge/snapshot.json"),
    ),
)
