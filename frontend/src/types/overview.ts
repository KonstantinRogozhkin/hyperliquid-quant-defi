// `/api/v1/overview`: the full desk snapshot.
import type {
  BuildInfo,
  ForwardPaperSummary,
  FundPortfoliosSummary,
  PaybackPayload,
  SystemHealthFlags,
  UwFeedSummary,
} from "../types.generated";
import type { PromotedAlphaPoolSummary } from "./alphaPool";
import type { AutopilotState, AutopilotTickPoint, AutopilotTrial, PaperRiskWatch } from "./autopilot";
import type { ActiveAnomaly } from "./diagnostics";
import type { CoinCalibration, MmFeatureHealth, SettlementMeta, SettlementStat } from "./marketMaking";
import type {
  AlphaPaperState,
  BorosMarket,
  CrossDexOpp,
  CrossDexPosition,
  EvmPoolArbRow,
  Hip3Opp,
  Hip3PaperState,
  Hip3PersistenceRow,
  PaperPositionRow,
  PaperTick,
  SpotPerpPaperState,
  SpotPerpScanSnapshot,
  YieldStrategyRow,
} from "./strategies";
import type { ArtifactFreshness, CircuitBreakerState, ReconciliationSummary, WorkerStatus } from "./system";
import type { TestnetAloLiveSummary, TestnetAuditRecord, TestnetRiskSnapshot } from "./testnet";

export interface OverviewPayload {
  generated_at_utc: string;
  build_info?: BuildInfo;
  worker_status?: WorkerStatus | null;
  artifact_freshness?: Record<string, ArtifactFreshness>;
  attribution?: Record<string, unknown> | null;
  paper?: {
    ticks: number;
    starting_capital_usd: number;
    equity_usd: number;
    return_pct: number;
    active_positions: number;
    cum_funding_usd?: number;
    cum_price_pnl_usd?: number | null;
    cum_costs_usd?: number;
    nav_guard_triggers?: number;
    nav_guard_triggered?: boolean;
    gross_hl?: number;
    gross_cex?: number;
  } | null;
  paper_ticks?: PaperTick[];
  paper_positions?: PaperPositionRow[];
  testnet_audit_recent?: TestnetAuditRecord[];
  testnet_risk?: TestnetRiskSnapshot | null;
  latency_bench?: {
    iterations: number;
    p50_us: number;
    p95_us: number;
    p99_us: number;
    throughput_ticks_per_sec: number;
  } | null;
  settlement_stats?: SettlementStat[];
  settlement_meta?: SettlementMeta | null;
  settlement_last_attempt?: SettlementMeta | null;
  frontier_history?: {
    observed_at_utc: string;
    ny_session: string;
    hlp_apr_pct: number;
    total_logged: Record<string, number>;
    hip3_persistence: Hip3PersistenceRow[];
  } | null;
  hip3?: {
    observed_at_ms: number;
    ny_session: string;
    builders_discovered: number;
    active_markets_count: number;
    total_hip3_day_vol_usd: number;
    cross_builder_opps: Hip3Opp[];
  } | null;
  hip3_paper?: Hip3PaperState | null;
  boros?: {
    active_markets_count: number;
    hl_and_spread_count: number;
    markets: BorosMarket[];
  } | null;
  yield_stack?: {
    inputs?: Record<string, unknown>;
    strategies: YieldStrategyRow[];
  } | null;
  cross_dex_paper?: {
    starting_capital_usd: number;
    equity_usd: number;
    cum_funding_usd: number;
    cum_basis_mtm_usd: number;
    cum_costs_usd: number;
    positions: Record<string, CrossDexPosition>;
    closed_pairs_count: number;
    payback_achieved_count: number;
  } | null;
  cex_dex_paper?: {
    starting_capital_usd: number;
    equity_usd: number;
    return_pct: number;
    cum_funding_usd: number;
    cum_basis_mtm_usd: number;
    cum_costs_usd: number;
    positions?: Record<string, unknown>;
    risk_telemetry?: Record<string, unknown>;
  } | null;
  circuit_breaker?: CircuitBreakerState | null;
  reconciliation?: ReconciliationSummary | null;
  portfolio_netting?: {
    gross_order_notional_usd: number;
    net_order_notional_usd: number;
    netted_offset_usd: number;
    netting_efficiency_pct: number;
    estimated_fee_savings_usd: number;
  } | null;
  cross_dex_all?: CrossDexOpp[];
  onchain_events?: {
    observed_at_utc: string;
    hlp_tvl_usd: number;
    hlp_mm_pnl?: Record<string, unknown>;
    alerts_count?: Record<string, number>;
    total_logged?: Record<string, number>;
    any_alert: boolean;
    active_alert_keys?: string[];
    new_alert_keys?: string[];
    h2_events?: Array<Record<string, unknown>>;
    h4_events?: Array<Record<string, unknown>>;
    h5_events?: Array<Record<string, unknown>>;
    h6_events?: Array<Record<string, unknown>>;
  } | null;
  liq_funding?: {
    whales_scanned: number;
    whales_with_positions: number;
    clusters: Array<Record<string, unknown>>;
    funding_micro: Array<Record<string, unknown>>;
  } | null;
  hyperevm?: {
    observed_at_utc?: string;
    chain?: Record<string, unknown>;
    l1_read_oracles?: Array<Record<string, unknown>>;
    evm_arb?: Array<EvmPoolArbRow>;
    vaults?: Array<Record<string, unknown>>;
  } | null;
  mm_calibration?: Record<string, CoinCalibration> | null;
  mm_session?: (Record<string, unknown> & { feature_health?: MmFeatureHealth }) | null;
  mm_paper_queue?: (Record<string, unknown> & { feature_health?: MmFeatureHealth }) | null;
  stat_arb_paper?: AlphaPaperState | null;
  boros_paper?: Record<string, unknown> | null;
  micro_alpha_paper?: AlphaPaperState | null;
  xsec_alpha_paper?: AlphaPaperState | null;
  xs_funding_shock_paper?: AlphaPaperState | null;
  xs_session_vol_paper?: AlphaPaperState | null;
  xs_clv_pressure_paper?: AlphaPaperState | null;
  xs_funding_vr_paper?: AlphaPaperState | null;
  listing_short_paper?: AlphaPaperState | null;
  promoted_alpha_pool_paper?: AlphaPaperState | null;
  options_vrp_paper?: AlphaPaperState | null;
  hip3_tradfi_mm_paper?: AlphaPaperState | null;
  hip3_equity_rv_paper?: AlphaPaperState | null;
  cex_dex_basis_paper?: AlphaPaperState | null;
  crowding_fade_paper?: AlphaPaperState | null;
  hlp_flow_liq_paper?: AlphaPaperState | null;
  promoted_alpha_pool_summary?: PromotedAlphaPoolSummary | null;
  forward_paper_summary?: ForwardPaperSummary | null;
  uw_feed_summary?: UwFeedSummary | null;
  fund_portfolios?: FundPortfoliosSummary | null;
  hlp_hedge?: Record<string, unknown> | null;
  hlp_metrics?: Record<string, unknown> | null;
  system_health_flags?: SystemHealthFlags | null;
  testnet_alo_live?: TestnetAloLiveSummary | null;
  active_anomalies?: ActiveAnomaly[];
  spot_perp_paper?: SpotPerpPaperState | null;
  spot_perp_scan?: SpotPerpScanSnapshot | null;
  autopilot?: AutopilotState | null;
  autopilot_watch?: PaperRiskWatch | null;
  /** Public scoreboard of the forward trial of Autopilot risk profiles (A-F). */
  autopilot_trial?: AutopilotTrial | null;
  /** Slim `tick_ms` / `net_equity_usd` series of recent Autopilot ticks (Home charts). */
  autopilot_equity_curve?: AutopilotTickPoint[] | null;
  payback?: PaybackPayload | null;
}
