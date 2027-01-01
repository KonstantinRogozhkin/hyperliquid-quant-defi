"""The job table: one :class:`JobDef` per scheduled job, grouped by module.

- ``research``: read-only market scans, the settlement study, external feeds, the data backup;
- ``carry``: the four carry sleeves, their risk monitor, Boros, the CEX x DEX basis and canary jobs;
- ``xs``: cross-sectional books, the promoted pool and the opt-in meta-combiner;
- ``alpha``: stat-arb, micro-alpha, listings, options and event books, the metamodel paper tick;
- ``mm``: market-making paper queue, its calibration, the HIP-3 TradFi maker;
- ``testnet``: the execution plane on Testnet and its read-only monitors;
- ``fund``: allocator, virtual portfolios, AI Arena worker, allocation research.

To add a job: define it in its group and put it into ``SCHEDULED_JOBS``. ``specs.build_job_specs`` turns the
table into runtime ``JobSpec`` objects.
"""

from __future__ import annotations

from hl_quant.scheduling.jobs import alpha, carry, fund, mm, research, testnet, xs
from hl_quant.scheduling.jobs.definition import JobDef

# Canonical order: the order of the status file, of ``--list`` and of jobs due in the same minute.
SCHEDULED_JOBS: tuple[JobDef, ...] = (
    research.ONCHAIN_EVENTS,
    research.MARKET_SNAPSHOT,
    alpha.METAMODEL_PAPER,
    testnet.TESTNET_EXECUTOR,
    testnet.TESTNET_ORPHAN_WATCHDOG,
    testnet.MM_TESTNET_LIVE,
    carry.CEX_DEX_PAPER,
    carry.CROSS_DEX_PAPER,
    research.FRONTIER_PERSISTENCE,
    carry.HIP3_PAPER,
    research.CROSS_DEX_SCAN,
    carry.SPOT_PERP_PAPER,
    alpha.STAT_ARB_PAPER,
    alpha.STAT_ARB_EXIT_MONITOR,
    research.HLP_DELTA_HEDGE,
    mm.MM_PAPER_QUEUE,
    research.HYPEREVM_DEFI_SCAN,
    research.LIQ_FUNDING_ALPHA,
    carry.CARRY_RISK_MONITOR,
    fund.AUTOPILOT_ALLOCATOR,
    fund.FUND_PORTFOLIOS,
    fund.AI_COUNCIL_TICK,
    mm.MM_CALIBRATION,
    carry.BOROS_PAPER,
    alpha.MICRO_ALPHA_PAPER,
    xs.XSEC_ALPHA_PAPER,
    xs.XS_FUNDING_SHOCK_PAPER,
    xs.XS_SESSION_VOL_PAPER,
    xs.XS_CLV_PRESSURE_PAPER,
    xs.XS_FUNDING_VR_PAPER,
    alpha.LISTING_SHORT_PAPER,
    xs.PROMOTED_ALPHA_POOL_PAPER,
    research.SETTLEMENT_STUDY,
    testnet.TESTNET_ATTRIBUTION,
    testnet.TESTNET_RISK_PROBE,
    testnet.TESTNET_RECONCILIATION,
    fund.ALLOCATION_ARCHIVE,
    alpha.OPTIONS_VRP_PAPER,
    mm.HIP3_TRADFI_MM_PAPER,
    alpha.HIP3_EQUITY_RV_PAPER,
    carry.CEX_DEX_BASIS_PAPER,
    carry.CEX_DEX_CANARY_DRY,
    alpha.CROWDING_FADE_PAPER,
    alpha.HLP_FLOW_LIQ_PAPER,
    fund.FORWARD_PAPER_TRACKER,
    fund.NMR_HEDGE_PAPER,
    fund.NMR_HEDGE_V3_PAPER,
    fund.NMR_HEDGE_V3_GRID_PAPER,
    research.UW_FEED_DAILY,
    research.DATA_BACKUP,
)
