"""Read-only market scans, the settlement study, external data feeds and the data backup."""

from __future__ import annotations

from hl_quant.common.env import crowdcent_slot, finzdata_max_tickers, uw_max_tickers
from hl_quant.scheduling.argv import data, flag_if, paper, paper_root, param_flags, telegram
from hl_quant.scheduling.jobs.definition import HourlyVariant, JobDef

ONCHAIN_EVENTS = JobDef(
    name="onchain_events",
    description="H2 Whale Liq + H4 HyperEVM + H6 Funding Regime + HLP PnL (15m)",
    timeout_s=300,
    readonly=True,
    bootstrap=True,
    gate="always",
    script="scripts/analytics/run_hl_onchain_event_tick.py",
    args=(
        "--state-dir",
        paper("hl_onchain_events"),
        telegram("--telegram-on-alert"),
    ),
)


MARKET_SNAPSHOT = JobDef(
    name="market_snapshot",
    description="Hyperliquid L2 + predicted fundings snapshot (hourly :50)",
    timeout_s=180,
    readonly=True,
    bootstrap=False,
    gate="always",
    script="scripts/analytics/collect_hyperliquid_market_data.py",
    args=(
        "snapshot",
        param_flags(("--coins", "HL_SNAPSHOT_COINS")),
        "--no-trades",
        "--output-root",
        data("raw/hyperliquid"),
    ),
)


FRONTIER_PERSISTENCE = JobDef(
    name="frontier_persistence",
    description="HIP-3 + Pendle Boros + HyperEVM Yield Stack Persistence (30m :20,:50)",
    timeout_s=240,
    readonly=True,
    bootstrap=True,
    gate="always",
    script="scripts/analytics/run_hl_frontier_persistence_tick.py",
    args=(
        "--data-root",
        paper_root,
    ),
)


CROSS_DEX_SCAN = JobDef(
    name="cross_dex_scan",
    description="5-DEX Funding & L2 Depth Opportunity Scan (30m :25,:55)",
    timeout_s=240,
    readonly=True,
    bootstrap=True,
    gate="always",
    script="scripts/analytics/run_cross_dex_arb_scan.py",
    args=(
        "--output-dir",
        paper("hl_cross_dex_v2"),
    ),
)


HLP_DELTA_HEDGE = JobDef(
    name="hlp_delta_hedge",
    description="HLP Vault Live Net Directional Delta-Hedge Analyzer (4h :31)",
    timeout_s=90,
    readonly=True,
    bootstrap=True,
    gate="always",
    script="scripts/analytics/run_hl_hlp_delta_hedge_tick.py",
    args=(
        "--data-root",
        paper_root,
    ),
)


HYPEREVM_DEFI_SCAN = JobDef(
    name="hyperevm_defi_scan",
    description="HyperEVM Chain 999 L1Read + V3 Depth + HLP Scan (4h :32)",
    hourly=HourlyVariant(
        flag="HL_STRESS_SCANNERS_HOURLY",
        description="HyperEVM Chain 999 L1Read + V3 Depth + HLP Scan (1h :32)",
    ),
    timeout_s=240,
    readonly=True,
    bootstrap=True,
    gate="always",
    script="scripts/analytics/run_hl_hyperevm_defi_scan.py",
    args=(
        "--output-dir",
        paper("hl_hyperevm_defi"),
    ),
)


LIQ_FUNDING_ALPHA = JobDef(
    name="liq_funding_alpha",
    description="H2 Whale Liquidation Clusters & :00 Funding Microstructure (4h :35)",
    hourly=HourlyVariant(
        flag="HL_STRESS_SCANNERS_HOURLY",
        description="H2 Whale Liquidation Clusters & :00 Funding Microstructure (1h :35)",
    ),
    timeout_s=240,
    readonly=True,
    bootstrap=True,
    gate="always",
    script="scripts/analytics/run_hl_liquidation_and_funding_alpha.py",
    args=(
        param_flags(
            ("--top-whales", "HL_LIQ_TOP_WHALES"),
            ("--top-funding-coins", "HL_LIQ_TOP_FUNDING_COINS"),
        ),
        "--lookback-hours",
        "6",
        "--output-dir",
        paper("hl_liq_funding_alpha"),
    ),
)


SETTLEMENT_STUDY = JobDef(
    name="settlement_study",
    description=":00 Hourly Funding Settlement OOS Study Refresh (daily 05:34 UTC)",
    # ~35 coins x (5,000-bar candles + ~3 funding pages) ~ 8.5k info weight, paced at
    # 900 weight/min to stay under Hyperliquid's per-IP limit -> ~10 min of collection.
    timeout_s=1500,
    readonly=True,
    bootstrap=True,
    gate="always",
    retries=0,
    script="scripts/analytics/run_hl_funding_settlement_study.py",
    args=(
        param_flags(
            ("--interval", "HL_SETTLEMENT_INTERVAL"),
            ("--max-coins", "HL_SETTLEMENT_MAX_COINS"),
        ),
        "--output-dir",
        paper("hl_funding_settlement_study"),
        "--report-path",
        paper("hl_funding_settlement_study/report.md"),
    ),
)


UW_FEED_DAILY = JobDef(
    name="uw_feed_daily",
    description="Daily Unusual Whales REST feed (greek_exposure/borrow/earnings + immutable vintage, 21:45 UTC)",
    timeout_s=300,
    readonly=True,
    bootstrap=False,
    gate="uw_feed",
    script="scripts/analytics/run_hl_uw_feed.py",
    args=(
        "--data-root",
        paper_root,
        "--max-tickers",
        lambda _ctx: [str(uw_max_tickers())],
    ),
)


# 10:58 runs into the only hour block without 2h, 3h, 4h or daily jobs, and even a run that times out
# ends well before the fund tick at :40.
DATA_BACKUP = JobDef(
    name="data_backup",
    description="Daily verified copy of the paper ledgers to a separate volume of this server (10:58 UTC)",
    timeout_s=900,
    readonly=True,
    bootstrap=True,
    gate="data_backup",
    # A second attempt would compare itself with the incomplete copy of the first one and pass.
    retries=0,
    script="scripts/ops/backup_hl_data.py",
    args=(
        "--data-root",
        paper_root,
    ),
)


CROWDCENT_RANKING_DAILY = JobDef(
    name="crowdcent_ranking_daily",
    description="Daily CrowdCent hyperliquid-ranking prediction & submission (14:15 UTC)",
    timeout_s=600.0,
    readonly=False,
    bootstrap=False,
    gate="crowdcent",
    script="scripts/analytics/run_hl_crowdcent_ranking.py",
    args=(
        "submit-daily",
        "--cache-dir",
        paper("hl_crowdcent"),
        flag_if(lambda: crowdcent_slot() == 1, "--include-experimental", "--primary-only"),
    ),
)


DAILY_PORTFOLIO_DIGEST = JobDef(
    name="daily_portfolio_digest",
    description="Daily 4-system Telegram digest (NMR Hedge, Allora, CrowdCent, Numerai, 11:17 UTC)",
    timeout_s=180.0,
    readonly=True,
    bootstrap=False,
    gate="daily_digest",
    script="scripts/analytics/run_hl_daily_digest.py",
    args=(
        "--data-root",
        paper_root,
        lambda ctx: ["--notify"] if ctx.telegram else [],
    ),
)


FINZDATA_FEED_DAILY = JobDef(
    name="finzdata_feed_daily",
    description="Daily FinzData REST feed (Macro Model, crypto flows, GEX, COT, short interest + vintage, 21:50 UTC)",
    timeout_s=300.0,
    readonly=True,
    bootstrap=False,
    gate="finzdata",
    script="scripts/analytics/run_hl_finzdata_feed.py",
    args=(
        "--data-root",
        paper_root,
        "--max-tickers",
        lambda _ctx: [str(finzdata_max_tickers())],
    ),
)
