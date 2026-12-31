"""Strategy registry SSOT: golden legacy views + registry invariants (P1.1 architecture audit).

(a) Every legacy strategy constant (``ARTIFACT_FILES``, ``STRATEGY_NAMES``, ``STRATEGY_MANDATES``,
    ``_STRATEGY_FOLDERS``, ...) is now derived from ``hl_quant.domain.strategy_registry`` and must stay
    byte-for-byte identical (content, key order and type) to the hand-written dicts it replaced. The golden
    values cover the strategies of ``registry_golden.RECORDED_STRATEGY_IDS``; a new one is not added to them.
(b) The registry itself keeps unique ids / aliases, non-overlapping namespaces and safe relative paths.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_position_spread as ps
from hl_quant import hl_strategy_updates as su
from hl_quant import hl_telemetry_diagnostics as td
from hl_quant import scheduler
from hl_quant.api import app as api_app
from hl_quant.diagnostics import standards
from hl_quant.domain import strategy_registry as sr
from hl_quant.domain.strategy_registry import (
    STRATEGY_REGISTRY,
    StrategyMandate,
    StrategyRegistry,
    StrategySpec,
)
from tests.invariants import registry_golden
from tests.invariants.registry_golden import RECORDED_STRATEGY_IDS, later_names, recorded

# Golden values captured from origin/main (9fa316f) BEFORE the registry refactor.
# Order matters: JSON payloads, the frontend and other tests depend on key order.

GOLDEN_ARTIFACT_FILES: list[tuple[str, str]] = [
    ("frontier_history", "hl_frontier_history/latest_summary.json"),
    ("hip3", "hl_hip3_arb/snapshot.json"),
    ("hip3_paper", "hl_hip3_paper/state.json"),
    ("spot_perp_paper", "hl_spot_perp_paper/state.json"),
    ("spot_perp_scan", "hl_spot_perp_paper/snapshot.json"),
    ("autopilot", "hl_autopilot/state.json"),
    ("autopilot_watch", "hl_autopilot/risk_watch.json"),
    ("benchmarks", "hl_benchmarks/daily_closes.json"),
    ("boros", "hl_boros/snapshot.json"),
    ("yield_stack", "hl_hyperevm_yield_stack/snapshot.json"),
    ("onchain_events", "hl_onchain_events/latest_snapshot.json"),
    ("liq_funding_alpha", "hl_liq_funding_alpha/snapshot.json"),
    ("metamodel_paper", "hl_metamodel/state.json"),
    ("cross_dex_paper", "hl_cross_dex_paper/state.json"),
    ("cex_dex_paper", "hl_cex_dex_paper/state.json"),
    ("stat_arb_paper", "hl_stat_arb_paper/state.json"),
    ("mm_paper_queue", "hl_mm_paper_queue/summary.json"),
    ("hlp_hedge", "hl_hlp_hedge/snapshot.json"),
    ("reconciliation", "hl_reconciliation/latest.json"),
    ("cross_dex_scan", "hl_cross_dex_v2/opportunities.parquet"),
    ("hyperevm_defi", "hl_hyperevm_defi/snapshot.json"),
    ("mm_calibration", "hl_mm_calibration/calibration.json"),
    ("settlement_study", "hl_funding_settlement_study/stats.parquet"),
    ("testnet_attribution", "hl_testnet_attribution/attribution.json"),
    ("testnet_audit", "hl_testnet_audit.jsonl"),
    ("testnet_risk", "hl_testnet_risk/latest.json"),
    ("circuit_breaker", "circuit_breaker.json"),
    ("portfolio_netting", "hl_autopilot/netting_snapshot.json"),
    ("worker_status", "hl_worker_status.json"),
    ("boros_paper", "hl_boros_paper/state.json"),
    ("micro_alpha_paper", "hl_micro_alpha_paper/state.json"),
    ("xsec_alpha_paper", "hl_xsec_alpha_paper/state.json"),
    ("xs_funding_shock_paper", "hl_xs_funding_shock_paper/state.json"),
    ("xs_session_vol_paper", "hl_xs_session_vol_paper/state.json"),
    ("xs_clv_pressure_paper", "hl_xs_clv_pressure_paper/state.json"),
    ("xs_funding_vr_paper", "hl_xs_funding_vr_paper/state.json"),
    ("listing_short_paper", "hl_listing_short_paper/state.json"),
    ("promoted_alpha_pool_paper", "hl_promoted_alpha_pool_paper/state.json"),
    ("xs_meta_combiner", "hl_xs_meta_combiner/state.json"),
    ("options_vrp_paper", "hl_options_vrp_paper/state.json"),
    ("hip3_tradfi_mm_paper", "hl_hip3_tradfi_mm_paper/state.json"),
    ("hip3_equity_rv_paper", "hl_hip3_equity_rv_paper/state.json"),
    ("cex_dex_basis_paper", "hl_cex_dex_basis_paper/state.json"),
    ("crowding_fade_paper", "hl_crowding_fade_paper/state.json"),
    ("hlp_flow_liq_paper", "hl_hlp_flow_liq_paper/state.json"),
    ("carry_risk_monitor", "hl_carry_risk_monitor/latest.json"),
    ("cex_dex_canary_dry", "hl_cex_dex_canary_dry/state.json"),
    ("fund_portfolios", "hl_portfolios/last_run.json"),
    ("forward_paper", "hl_forward_paper/state.json"),
    ("nmr_hedge_paper", "hl_nmr_hedge/state.json"),
    ("uw_feed", "hl_uw_feed/snapshot.json"),
    ("ai_council_tick", "hl_ai_council/last_run.json"),
    ("data_backup", "hl_data_backup/latest.json"),
]

GOLDEN_API_ROUTE_ALIASES: list[tuple[str, str]] = [
    ("mm_as", "mm_paper_queue"),
    ("mm_as_sleeve", "mm_paper_queue"),
    ("spot_perp_paper", "spot_perp"),
    ("cross_dex_paper", "cross_dex"),
    ("metamodel_paper", "metamodel"),
    ("nmr_hedge", "nmr_hedge_paper"),
]

GOLDEN_STRATEGY_MODE_MAP: list[tuple[str, str]] = [
    ("testnet_alo", "testnet"),
    ("mm_testnet", "testnet"),
    ("mainnet", "mainnet"),
]

GOLDEN_STRATEGY_NAMES: list[tuple[str, str]] = [
    ("autopilot", "Capital Autopilot"),
    ("spot_perp", "HyperCore Spot+Perp (+HLP Sweep)"),
    ("cross_dex", "Cross-DEX (HL×Lighter×Ext)"),
    ("cex_dex_paper", "CEX×DEX Multi-Venue (HL×OKX/Bybit/Bin)"),
    ("stat_arb_paper", "Stat-Arb Pairs (Zero-Beta)"),
    ("hip3_paper", "HIP-3 Growth Split-Margin"),
    ("boros_paper", "Pendle Boros YU Paper"),
    ("micro_alpha_paper", "Micro-Alpha (:00 + H2)"),
    ("xsec_alpha_paper", "Cross-Sectional 24h Reversal (HyperCore)"),
    ("xs_funding_shock_paper", "Cross-Sectional Funding-Shock (LIQ30)"),
    ("xs_session_vol_paper", "Cross-Sectional US-Session + Vol-Surge (LIQ30)"),
    ("xs_clv_pressure_paper", "Cross-Sectional CLV-14 Bar-Pressure (LIQ30)"),
    ("xs_funding_vr_paper", "Cross-Sectional Funding-Vol + VarRatio (LIQ30)"),
    ("listing_short_paper", "New-Listing Short (BTC-beta hedged)"),
    ("promoted_alpha_pool_paper", "Promoted Neutral Alpha Pool (Sandbox)"),
    ("crisis_cta", "Crisis-Alpha CTA (TSMOM)"),
    ("metamodel", "6-Family Metamodel (Obs)"),
    ("testnet_alo_live", "Live Testnet ALO"),
    ("mm_paper_queue", "Paper MM Queue (AS)"),
    ("options_vrp_paper", "Options VRP (BTC/ETH Winged Iron Condor)"),
    ("hip3_tradfi_mm_paper", "HIP-3 TradFi Equity Perps Maker MM"),
    ("hip3_equity_rv_paper", "HIP-3 Equity/RWA Sector-Neutral RV"),
    ("cex_dex_basis_paper", "CEX×DEX Basis Dislocation MR"),
    ("crowding_fade_paper", "HL Positioning Crowding Fade"),
    ("hlp_flow_liq_paper", "HLP Flow & Liq-Wall Magnet"),
    ("nmr_hedge_paper", "Counter-NMR Hedge (Bybit UTA + HL Bear CTA)"),
]

GOLDEN_STRATEGY_STATE_FILES: list[tuple[str, str]] = [
    ("hip3_paper", "hl_hip3_paper/state.json"),
    ("cex_dex_paper", "hl_cex_dex_paper/state.json"),
    ("cross_dex_paper", "hl_cross_dex_paper/state.json"),
    ("stat_arb_paper", "hl_stat_arb_paper/state.json"),
    ("spot_perp_paper", "hl_spot_perp_paper/state.json"),
    ("autopilot", "hl_autopilot/state.json"),
]

GOLDEN_STRATEGY_ID_ALIASES: list[tuple[str, str]] = [
    ("spot_perp_paper", "spot_perp"),
    ("cross_dex_paper", "cross_dex"),
    ("metamodel_paper", "metamodel"),
    ("mm_as_sleeve", "mm_paper_queue"),
    ("mm_as", "mm_paper_queue"),
    ("nmr_hedge", "nmr_hedge_paper"),
]

GOLDEN_TELEMETRY_STRATEGY_FOLDERS: list[tuple[str, str]] = [
    ("spot_perp_paper", "hl_spot_perp_paper"),
    ("cross_dex_paper", "hl_cross_dex_paper"),
    ("cex_dex_paper", "hl_cex_dex_paper"),
    ("hip3_paper", "hl_hip3_paper"),
    ("stat_arb_paper", "hl_stat_arb_paper"),
    ("boros_paper", "hl_boros_paper"),
    ("micro_alpha_paper", "hl_micro_alpha_paper"),
    ("xsec_alpha_paper", "hl_xsec_alpha_paper"),
    ("xs_funding_shock_paper", "hl_xs_funding_shock_paper"),
    ("xs_session_vol_paper", "hl_xs_session_vol_paper"),
    ("xs_clv_pressure_paper", "hl_xs_clv_pressure_paper"),
    ("xs_funding_vr_paper", "hl_xs_funding_vr_paper"),
    ("listing_short_paper", "hl_listing_short_paper"),
    ("promoted_alpha_pool_paper", "hl_promoted_alpha_pool_paper"),
]

GOLDEN_CARRY_SLEEVE_NAMES: tuple[str, ...] = (
    "spot_perp_paper",
    "cross_dex_paper",
    "hip3_paper",
    "cex_dex_paper",
)

GOLDEN_EXPERIMENTAL_ANALYTICS_IDS: frozenset[str] = frozenset(
    {
        "listing_short_paper",
        "metamodel",
        "mm_paper_queue",
        "options_vrp_paper",
        "hip3_tradfi_mm_paper",
        "hip3_equity_rv_paper",
        "cex_dex_basis_paper",
        "crowding_fade_paper",
        "hlp_flow_liq_paper",
        "promoted_alpha_pool_paper",
        "testnet_alo_live",
    }
)

GOLDEN_STRATEGY_MANDATES: list[tuple[str, list[tuple[str, str]]]] = [
    (
        "autopilot",
        [
            ("max_leverage", "1.5x (weighted)"),
            ("max_dd_pct", "5.0% (global circuit breaker)"),
            ("venue_caps", "Yield Stack 40% · Tier-0 floor 5% · XS total <=20% · Crisis CTA <=2% · Single Sleeve <=30%"),
            ("redemption_window_en", "T+0 (Tier-0 + cash) / T+1h (perps) / T+4d (HLP + Boros)"),
            ("redemption_window_ru", "T+0 (Tier-0 + кэш) / T+1ч (перпы) / T+4д (HLP + Boros)"),
            ("fee_structure", "1% annual mgmt + 10% HWM perf fee (quarterly)"),
        ],
    ),
    (
        "spot_perp",
        [
            ("max_leverage", "2.0x Large / 1.5x Mid / 1.25x Small"),
            ("max_dd_pct", "5.0%"),
            ("venue_caps", "HyperCore Spot + Perp + 10% HLP + Boros Fixed Lock"),
            ("redemption_window_en", "T+1h (or T+4d if Boros fixed-rate locked)"),
            ("redemption_window_ru", "T+1ч (или T+4д при активном локе Boros)"),
            ("fee_structure", "1% mgmt + 20% perf"),
        ],
    ),
    (
        "cross_dex",
        [
            ("max_leverage", "2.0x per leg"),
            ("max_dd_pct", "5.0%"),
            ("venue_caps", "Hyperliquid x Lighter x Extended (L2 <=5 bps)"),
            ("redemption_window_en", "T+1h liquid unwind"),
            ("redemption_window_ru", "T+1ч ликвидное закрытие"),
            ("fee_structure", "1% mgmt + 20% perf"),
        ],
    ),
    (
        "cex_dex_paper",
        [
            ("max_leverage", "3.0x per leg, 2.0x on coins close to their liquidation at 3x"),
            ("max_dd_pct", "5.0%"),
            ("venue_caps", "<=25% margin per single CEX (OKX / Bybit / Binance)"),
            ("redemption_window_en", "T+1h multi-venue unwind"),
            ("redemption_window_ru", "T+1ч мультибиржевое закрытие"),
            ("fee_structure", "1% mgmt + 20% perf"),
        ],
    ),
    (
        "stat_arb_paper",
        [
            ("max_leverage", "2.0x per leg"),
            ("max_dd_pct", "5.0%"),
            ("venue_caps", "Zero-beta HyperCore pairs (<=4 concurrent pairs)"),
            ("redemption_window_en", "T+1h pair unwind"),
            ("redemption_window_ru", "T+1ч закрытие пар"),
            ("fee_structure", "1% mgmt + 20% perf"),
        ],
    ),
    (
        "xsec_alpha_paper",
        [
            ("max_leverage", "1.5x gross (2.0x hard cap)"),
            ("max_dd_pct", "6.0% half-lev / 12.0% halt"),
            ("venue_caps", "Ultra-liquid HyperCore perps (OI>=$10M, Vol>=$10M, <=1% OI/coin, BTC-beta neutral)"),
            ("redemption_window_en", "T+1h liquid basket unwind"),
            ("redemption_window_ru", "T+1ч ликвидное закрытие корзины"),
            ("fee_structure", "1% mgmt + 20% perf"),
        ],
    ),
    (
        "xs_funding_shock_paper",
        [
            ("max_leverage", "1.5x gross (2.0x hard cap)"),
            ("max_dd_pct", "8.0% half-lev / 12.0% halt"),
            ("venue_caps", "Liquid HyperCore LIQ30 perps (OI>=$6M, Vol>=$5M, <=1% OI/coin, hourly zero-phase EMA, BTC-beta neutral)"),
            ("redemption_window_en", "T+1h liquid basket unwind"),
            ("redemption_window_ru", "T+1ч ликвидное закрытие корзины"),
            ("fee_structure", "1% mgmt + 20% perf"),
        ],
    ),
    (
        "xs_session_vol_paper",
        [
            ("max_leverage", "1.5x gross (2.0x hard cap)"),
            ("max_dd_pct", "8.0% half-lev / 12.0% halt"),
            ("venue_caps", "Liquid HyperCore LIQ30 perps (50% 14d US 13-21 UTC BTC-resid + 50% 12h/168h Vol-Surge, Deribit DVOL spike guard, <=1% OI/coin, BTC-beta neutral)"),
            ("redemption_window_en", "T+1h liquid basket unwind"),
            ("redemption_window_ru", "T+1ч ликвидное закрытие корзины"),
            ("fee_structure", "1% mgmt + 20% perf"),
        ],
    ),
    (
        "xs_clv_pressure_paper",
        [
            ("max_leverage", "1.25x gross (2.0x hard cap)"),
            ("max_dd_pct", "8.0% half-lev / 12.0% halt"),
            ("venue_caps", "Liquid HyperCore LIQ30 perps (14d unweighted CLV rank [-1,+1], <=1% OI/coin, BTC-beta neutral)"),
            ("redemption_window_en", "T+1h liquid basket unwind"),
            ("redemption_window_ru", "T+1ч ликвидное закрытие корзины"),
            ("fee_structure", "1% mgmt + 20% perf"),
        ],
    ),
    (
        "xs_funding_vr_paper",
        [
            ("max_leverage", "1.5x gross (2.0x hard cap)"),
            ("max_dd_pct", "8.0% half-lev / 12.0% halt"),
            ("venue_caps", "Liquid HyperCore LIQ30 perps (50% 30d Spot-vs-Perp Funding Decoupling + 50% 14d Multi-Horizon Variance Ratio, <=1% OI/coin, BTC-beta neutral)"),
            ("redemption_window_en", "T+1h liquid basket unwind"),
            ("redemption_window_ru", "T+1ч ликвидное закрытие корзины"),
            ("fee_structure", "1% mgmt + 20% perf"),
        ],
    ),
    (
        "listing_short_paper",
        [
            ("max_leverage", "1.5x gross (6 slots x [10% short + 15% BTC hedge])"),
            ("max_dd_pct", "25.0% entry halt / +100% per-position catastrophe stop"),
            ("venue_caps", "New HyperCore main-dex perps with day 0-1 volume >= $20M, 30d hold, beta=1.5 BTC hedge (0% Autopilot allocation until 6+ closed paper trades)"),
            ("redemption_window_en", "T+1h liquid unwind (Observation)"),
            ("redemption_window_ru", "T+1ч ликвидное закрытие (Наблюдение)"),
            ("fee_structure", "1% mgmt + 20% perf"),
        ],
    ),
    (
        "promoted_alpha_pool_paper",
        [
            ("max_leverage", "1.5x gross (0.75x long + 0.75x short, BTC-beta neutral)"),
            ("max_dd_pct", "8.0% half-lev / 12.0% halt (per-model auto-quarantine at -6.0% DD)"),
            ("venue_caps", "Daily-replenished orthogonal neutral alpha pool (8-feature isolated sandbox, <=12% coin cap, <=1% OI/coin; 0% Sandbox observation until Forward Judge)"),
            ("redemption_window_en", "T+1h liquid basket unwind (Sandbox Pool)"),
            ("redemption_window_ru", "T+1ч ликвидное закрытие корзины (Пул Полигона)"),
            ("fee_structure", "1% mgmt + 20% perf"),
        ],
    ),
    (
        "hip3_paper",
        [
            ("max_leverage", "2.0x split-margin"),
            ("max_dd_pct", "5.0%"),
            ("venue_caps", "Clean HIP-3 cross-builder pairs (<=35 bps oracle div exit)"),
            ("redemption_window_en", "T+1h builder unwind"),
            ("redemption_window_ru", "T+1ч закрытие HIP-3"),
            ("fee_structure", "1% mgmt + 20% perf"),
        ],
    ),
    (
        "boros_paper",
        [
            ("max_leverage", "4.0x YU notional (25% margin lock)"),
            ("max_dd_pct", "5.0%"),
            ("venue_caps", "Pendle Boros fixed-rate YU x HyperCore / CEX perps (OI >= $100k, 24h Vol >= $10k)"),
            ("redemption_window_en", "T+1h liquid close (or hold to TTM maturity)"),
            ("redemption_window_ru", "T+1ч ликвидное закрытие (или до экспирации TTM)"),
            ("fee_structure", "1% mgmt + 20% perf"),
        ],
    ),
    (
        "micro_alpha_paper",
        [
            ("max_leverage", "1.5x gross (4.0x margin)"),
            ("max_dd_pct", "5.0%"),
            ("venue_caps", "HyperCore :00 funding settlement capture + H2 liquidation bounce (BTC-beta hedged)"),
            ("redemption_window_en", "T+1h intraday unwind"),
            ("redemption_window_ru", "T+1ч внутридневное закрытие"),
            ("fee_structure", "1% mgmt + 20% perf"),
        ],
    ),
    (
        "crisis_cta",
        [
            ("max_leverage", "1.5x gross (<=10% of Autopilot NAV)"),
            ("max_dd_pct", "10.0% (trailing stop + -3.0σ squeeze guard)"),
            ("venue_caps", "HyperCore TSMOM trend-following (BTC · ETH · SOL · HYPE · PAXG · HIP-3 RWA)"),
            ("redemption_window_en", "T+1h liquid perp unwind"),
            ("redemption_window_ru", "T+1ч ликвидное закрытие перпов"),
            ("fee_structure", "Internal Autopilot Sleeve (0% standalone fee)"),
        ],
    ),
    (
        "metamodel",
        [
            ("max_leverage", "2.0x"),
            ("max_dd_pct", "5.0% (Observation-only unless Sharpe >= 0.50)"),
            ("venue_caps", "Hyperliquid x CEX shadow ledger (5 bps BBO drag)"),
            ("redemption_window_en", "T+1h (Observation)"),
            ("redemption_window_ru", "T+1ч (Наблюдение)"),
            ("fee_structure", "1% mgmt + 20% perf"),
        ],
    ),
    (
        "testnet_alo_live",
        [
            ("max_leverage", "1.5x"),
            ("max_dd_pct", "5.0% kill-switch / 10.0% capital floor"),
            ("venue_caps", "Hyperliquid Testnet ALO post-only (hard-pinned)"),
            ("redemption_window_en", "T+1h Testnet flatten"),
            ("redemption_window_ru", "T+1ч закрытие Testnet"),
            ("fee_structure", "Live Testnet ALO (0% fees)"),
        ],
    ),
    (
        "mm_paper_queue",
        [
            ("max_leverage", "1.0x ($100 max inventory / coin)"),
            ("max_dd_pct", "5.0% (high-volatility & wide-spread circuit breakers)"),
            ("venue_caps", "HyperCore L2 ALO Queue (BTC · ETH · SOL · HYPE, non-adverse κ)"),
            ("redemption_window_en", "T+15m passive queue flatten"),
            ("redemption_window_ru", "T+15м закрытие котировок MM"),
            ("fee_structure", "Paper MM Queue (1.5 bps maker fee + calibrated adverse selection)"),
        ],
    ),
    (
        "options_vrp_paper",
        [
            ("max_leverage", "8% of NAV at risk across condors (defined-risk wings, short legs ~2.6x NAV)"),
            ("max_dd_pct", "5.0% hard trailing DD stop"),
            ("venue_caps", "Deribit 1-7 DTE Options + Hyperliquid Perp Delta Hedge"),
            ("redemption_window_en", "Daily mark-to-market / T+1 flatten"),
            ("redemption_window_ru", "Ежедневная переоценка / T+1 закрытие"),
            ("fee_structure", "Paper (3 bps option notional, 1.5 bps Friday delivery + 1.5 bps perp hedge)"),
        ],
    ),
    (
        "hip3_tradfi_mm_paper",
        [
            ("max_leverage", "2.0x gross leverage cap (25% per symbol)"),
            ("max_dd_pct", "10.0% hard trailing DD stop"),
            ("venue_caps", "HIP-3 Growth Mode DEXes (xyz · io · para)"),
            ("redemption_window_en", "T+15m passive quote flatten"),
            ("redemption_window_ru", "T+15м закрытие котировок MM"),
            ("fee_structure", "Paper (0.30 bps Growth Mode maker fee + adverse selection)"),
        ],
    ),
    (
        "hip3_equity_rv_paper",
        [
            ("max_leverage", "2.1x gross leverage cap (15% per symbol)"),
            ("max_dd_pct", "6.0% hard trailing DD stop"),
            ("venue_caps", "HIP-3 xyz clusters (Semis · Tech · Macro · Crypto-Proxy)"),
            ("redemption_window_en", "T+1h hourly mark / rebalance"),
            ("redemption_window_ru", "T+1ч переоценка / ребаланс"),
            ("fee_structure", "Paper (0.30 bps Growth Mode maker fee + 2.5 bps slippage)"),
        ],
    ),
    (
        "cex_dex_basis_paper",
        [
            ("max_leverage", "3.0x per leg (max 4 pairs, 2 per CEX venue)"),
            ("max_dd_pct", "5.0% hard trailing DD stop"),
            ("venue_caps", "Hyperliquid vs 9 CEX venues (|basis| >= 15 bps entry, <= 4 bps exit)"),
            ("redemption_window_en", "T+1h convergence / 24h time-stop, 72h while the carry pays"),
            ("redemption_window_ru", "T+1ч схождение / 24ч тайм-стоп, 72ч пока платит фандинг"),
            ("fee_structure", "Paper (Hyperliquid maker + CEX taker fees, 2 bps slippage)"),
        ],
    ),
    (
        "crowding_fade_paper",
        [
            ("max_leverage", "1.5x gross leverage cap (10% per coin)"),
            ("max_dd_pct", "6.0% hard trailing DD stop"),
            ("venue_caps", "Top-40 liquid Hyperliquid native perps (dollar-neutral)"),
            ("redemption_window_en", "T+1h mark / 4h rebalance"),
            ("redemption_window_ru", "T+1ч переоценка / 4ч ребаланс"),
            ("fee_structure", "Paper (1.5 bps maker fee + 2.0 bps slippage)"),
        ],
    ),
    (
        "hlp_flow_liq_paper",
        [
            ("max_leverage", "1.2x gross leverage cap (12% per coin)"),
            ("max_dd_pct", "5.0% hard trailing DD stop"),
            ("venue_caps", "Hyperliquid native perps (H5 HLP skew + H2 liq wall + H6 stress gate)"),
            ("redemption_window_en", "T+1h rebalance / instant toxic-flow stand-down"),
            ("redemption_window_ru", "T+1ч ребаланс / мгновенный выход при токсичном потоке"),
            ("fee_structure", "Paper (1.5 bps maker fee + 2.0 bps slippage)"),
        ],
    ),
    (
        "nmr_hedge_paper",
        [
            ("max_leverage", "1.0x NMR hedge + Bear CTA capped by venue headroom"),
            ("max_dd_pct", "Bybit equity floor stop-out + independent venue liquidation guard"),
            ("venue_caps", "Numerai Spot NMR (112.16) · Bybit UTA (funding-gated NMR/proxy) · Hyperliquid Bear CTA (BTC/ETH/SOL)"),
            ("redemption_window_en", "4h paper rebalance (30-day forward gate)"),
            ("redemption_window_ru", "Ребаланс раз в 4ч (бумажный тест 30 дней)"),
            ("fee_structure", "Paper (10 bps roundtrip + live 4h/8h funding)"),
        ],
    ),
]


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False).encode("utf-8")


# --------------------------------------------------------------------------- (a) golden legacy views


@pytest.mark.parametrize(
    ("actual", "golden"),
    [
        pytest.param(api_app.ARTIFACT_FILES, GOLDEN_ARTIFACT_FILES, id="api.app.ARTIFACT_FILES"),
        pytest.param(api_app._STRATEGY_ROUTE_ALIASES, GOLDEN_API_ROUTE_ALIASES, id="api.app._STRATEGY_ROUTE_ALIASES"),
        pytest.param(standards.STRATEGY_MODE_MAP, GOLDEN_STRATEGY_MODE_MAP, id="standards.STRATEGY_MODE_MAP"),
        pytest.param(ar.STRATEGY_NAMES, GOLDEN_STRATEGY_NAMES, id="hl_analytics_risk.STRATEGY_NAMES"),
        pytest.param(ps.STRATEGY_STATE_FILES, GOLDEN_STRATEGY_STATE_FILES, id="hl_position_spread.STRATEGY_STATE_FILES"),
        pytest.param(su.STRATEGY_ID_ALIASES, GOLDEN_STRATEGY_ID_ALIASES, id="hl_strategy_updates.STRATEGY_ID_ALIASES"),
        pytest.param(td._STRATEGY_FOLDERS, GOLDEN_TELEMETRY_STRATEGY_FOLDERS, id="hl_telemetry._STRATEGY_FOLDERS"),
    ],
)
def test_derived_str_dicts_match_golden(actual: dict[str, str], golden: list[tuple[str, str]]) -> None:
    assert type(actual) is dict
    kept = recorded(actual)
    assert list(kept.items()) == golden
    assert _json_bytes(kept) == _json_bytes(dict(golden))


def test_strategy_mandates_match_golden() -> None:
    assert type(su.STRATEGY_MANDATES) is dict
    kept = recorded(su.STRATEGY_MANDATES)
    assert [(k, list(v.items())) for k, v in kept.items()] == GOLDEN_STRATEGY_MANDATES
    assert all(type(v) is dict for v in su.STRATEGY_MANDATES.values())
    golden_dict = {k: dict(v) for k, v in GOLDEN_STRATEGY_MANDATES}
    assert _json_bytes(kept) == _json_bytes(golden_dict)


def test_carry_sleeve_names_match_golden() -> None:
    assert type(scheduler.CARRY_SLEEVE_NAMES) is tuple
    assert recorded(scheduler.CARRY_SLEEVE_NAMES) == GOLDEN_CARRY_SLEEVE_NAMES


def test_experimental_analytics_ids_match_golden() -> None:
    assert type(ar.EXPERIMENTAL_ANALYTICS_IDS) is frozenset
    assert recorded(ar.EXPERIMENTAL_ANALYTICS_IDS) == GOLDEN_EXPERIMENTAL_ANALYTICS_IDS


def test_view_builders_return_fresh_objects() -> None:
    """Mutating one derived constant must never leak into the registry or another view."""
    first = sr.strategy_mandates()
    first["autopilot"]["max_leverage"] = "mutated"
    assert sr.strategy_mandates()["autopilot"]["max_leverage"] == "1.5x (weighted)"
    assert sr.strategy_display_names() is not sr.strategy_display_names()


# --------------------------------------------------------------------------- (b) registry invariants


def _all_specs() -> list[StrategySpec]:
    return list(STRATEGY_REGISTRY)


def test_ids_are_unique_and_no_recorded_strategy_is_lost() -> None:
    ids = [spec.id for spec in _all_specs()]
    assert len(ids) == len(set(ids)) == len(STRATEGY_REGISTRY)
    assert STRATEGY_REGISTRY.ids == tuple(ids)
    assert RECORDED_STRATEGY_IDS <= set(ids)


def test_a_later_strategy_cannot_hide_a_recorded_one() -> None:
    """Goldens skip the names of later strategies, so none of those may be a recorded name."""
    names = {name for spec in _all_specs() if spec.id in RECORDED_STRATEGY_IDS for name in (spec.id, spec.analytics_id, *spec.aliases)}
    assert not later_names() & names


def test_aliases_unique_and_disjoint_from_ids() -> None:
    ids = {spec.id for spec in _all_specs()}
    aliases = [alias for spec in _all_specs() for alias in spec.aliases]
    assert len(aliases) == len(set(aliases))
    assert not set(aliases) & ids
    for spec in _all_specs():
        assert spec.id not in spec.aliases


def test_analytics_ids_and_route_aliases_unique_and_disjoint() -> None:
    analytics_ids = [spec.analytics_id for spec in _all_specs() if spec.analytics_id is not None]
    route_aliases = [alias for spec in _all_specs() for alias in spec.route_aliases]
    artifact_keys = [spec.artifact_key for spec in _all_specs() if spec.artifact_key is not None]
    assert len(analytics_ids) == len(set(analytics_ids))
    assert len(route_aliases) == len(set(route_aliases))
    assert len(artifact_keys) == len(set(artifact_keys))
    assert not set(route_aliases) & set(analytics_ids)


def test_all_artifact_paths_are_relative_without_traversal() -> None:
    checked = 0
    for spec in _all_specs():
        for path in (spec.artifact_dir, spec.state_file, spec.artifact_file):
            if path is None:
                continue
            checked += 1
            assert not path.startswith(("/", "\\", "~")), (spec.id, path)
            assert "\\" not in path and ":" not in path, (spec.id, path)
            assert ".." not in path.split("/"), (spec.id, path)
            assert all(part not in ("", ".") for part in path.split("/")), (spec.id, path)
    assert checked > 0


def test_lookup_helpers() -> None:
    assert STRATEGY_REGISTRY.get("hip3_paper").display_name == "HIP-3 Growth Split-Margin"
    assert STRATEGY_REGISTRY.find("nope") is None
    assert "mm_as" in STRATEGY_REGISTRY and "mm_paper_queue" not in STRATEGY_REGISTRY
    assert STRATEGY_REGISTRY.by_alias("mm_paper_queue") is STRATEGY_REGISTRY.get("mm_as")
    assert STRATEGY_REGISTRY.by_analytics_id("spot_perp") is STRATEGY_REGISTRY.get("spot_perp_paper")
    assert STRATEGY_REGISTRY.resolve("  Hip3_Carry ") is STRATEGY_REGISTRY.get("hip3_paper")
    assert STRATEGY_REGISTRY.resolve("testnet_executor") is STRATEGY_REGISTRY.get("testnet_alo")
    assert STRATEGY_REGISTRY.resolve("") is None
    assert STRATEGY_REGISTRY.resolve(None) is None
    with pytest.raises(KeyError):
        STRATEGY_REGISTRY.get("unknown_strategy")
    with pytest.raises(KeyError):
        sr.artifact_file_entry("crisis_cta")


def test_specs_are_frozen() -> None:
    spec = STRATEGY_REGISTRY.get("autopilot")
    with pytest.raises(AttributeError):
        spec.id = "x"  # type: ignore[misc]
    assert spec.mandate is not None
    with pytest.raises(AttributeError):
        spec.mandate.max_leverage = "x"  # type: ignore[misc]


def test_names_and_mandates_cover_the_same_analytics_ids() -> None:
    assert set(ar.STRATEGY_NAMES) == set(su.STRATEGY_MANDATES)


def test_every_strategy_artifact_is_exposed_by_api() -> None:
    for spec in _all_specs():
        if spec.artifact_key is not None:
            hint = f'add artifact_file_entry("{spec.id}") to ARTIFACT_FILES in api/app.py'
            assert api_app.ARTIFACT_FILES.get(spec.artifact_key) == spec.artifact_file, hint


def test_registry_aliases_agree_with_canonical_strategy_id() -> None:
    for spec in _all_specs():
        assert standards.canonical_strategy_id(spec.id) == spec.id
        for alias in spec.aliases:
            assert standards.canonical_strategy_id(alias) == spec.id, alias


def test_registry_modes_agree_with_strategy_mode() -> None:
    for spec in _all_specs():
        assert standards.strategy_mode(spec.id) == spec.mode
        for alias, mode in spec.alias_modes:
            assert standards.strategy_mode(alias) == mode


# --------------------------------------------------------------------------- registry validation


def test_registry_rejects_duplicate_ids_and_alias_clashes() -> None:
    with pytest.raises(ValueError, match="duplicate strategy id"):
        StrategyRegistry([StrategySpec(id="a"), StrategySpec(id="a")])
    with pytest.raises(ValueError, match="duplicate alias"):
        StrategyRegistry([StrategySpec(id="a", aliases=("x",)), StrategySpec(id="b", aliases=("x",))])
    with pytest.raises(ValueError, match="aliases collide with strategy ids"):
        StrategyRegistry([StrategySpec(id="a"), StrategySpec(id="b", aliases=("a",))])
    with pytest.raises(ValueError, match="duplicate artifact dir 'hl_a'"):
        StrategyRegistry([StrategySpec(id=i, artifact_dir="hl_a", artifact_key=i) for i in ("a", "b")])
    with pytest.raises(ValueError, match="route aliases collide"):
        StrategyRegistry(
            [
                StrategySpec(id="a", display_name="A", analytics_id="a"),
                StrategySpec(id="b", display_name="B", analytics_id="b", route_aliases=("a",)),
            ]
        )


@pytest.mark.parametrize("bad_dir", ["/abs", "../escape", "hl_x/../../etc", "a\\b", "c:/x", "", "a//b", "./a"])
def test_registry_rejects_unsafe_artifact_paths(bad_dir: str) -> None:
    with pytest.raises(ValueError, match="unsafe artifact path"):
        StrategyRegistry([StrategySpec(id="a", artifact_dir=bad_dir, artifact_key="a")])


def test_registry_rejects_inconsistent_specs() -> None:
    with pytest.raises(ValueError, match="analytics_id requires display_name"):
        StrategyRegistry([StrategySpec(id="a", analytics_id="a")])
    with pytest.raises(ValueError, match="require analytics_id"):
        StrategyRegistry([StrategySpec(id="a", display_name="A")])
    with pytest.raises(ValueError, match="require artifact_dir"):
        StrategyRegistry([StrategySpec(id="a", telemetry_sleeve=True)])
    with pytest.raises(ValueError, match="alias_modes key"):
        StrategyRegistry([StrategySpec(id="a", alias_modes=(("x", "testnet"),))])
    with pytest.raises(ValueError, match="invalid strategy id"):
        StrategyRegistry([StrategySpec(id="Mixed_Case")])


def test_legacy_order_appends_new_members_in_registry_order() -> None:
    items = [("a", 1), ("b", 2), ("c", 3), ("d", 4)]
    assert sr._apply_legacy_order(items, ("c", "a")) == [("c", 3), ("a", 1), ("b", 2), ("d", 4)]
    with pytest.raises(ValueError):
        sr._apply_legacy_order(items, ("zzz",))
    with pytest.raises(ValueError):
        sr._apply_legacy_order(items, ("a", "a"))


def test_new_strategy_flows_into_views_without_touching_legacy_orders() -> None:
    mandate = StrategyMandate("1x", "5%", "venue", "T+1h", "T+1ч", "fee")
    extra = StrategySpec(
        id="new_paper",
        engine="carry",
        display_name="New Paper",
        analytics_id="new_paper",
        artifact_dir="hl_new_paper",
        artifact_key="new_paper",
        carry_sleeve=True,
        telemetry_sleeve=True,
        mandate=mandate,
    )
    reg = StrategyRegistry([*STRATEGY_REGISTRY, extra])
    assert list(sr.strategy_display_names(reg))[-1] == "new_paper"
    assert list(sr.strategy_mandates(reg))[-1] == "new_paper"
    assert sr.carry_sleeve_ids(reg)[-1] == "new_paper"
    assert sr.telemetry_sleeve_folders(reg)["new_paper"] == "hl_new_paper"
    assert sr.artifact_file_entry("new_paper", reg) == ("new_paper", "hl_new_paper/state.json")
    # Engine-derived sets pick the new sleeve up without any hand-written list.
    assert sr.carry_stress_ids(reg)[-1] == "new_paper"
    assert sr.market_neutral_sleeve_ids(reg)[-1] == "new_paper"
    assert sr.analytics_artifact_dirs("carry", registry=reg)["new_paper"] == "hl_new_paper"


# --------------------------------------------------------------------------- goldens and later strategies


def test_goldens_skip_only_the_idle_entries_of_a_later_strategy(monkeypatch: pytest.MonkeyPatch) -> None:
    later = StrategySpec(id="later_paper", engine="carry", aliases=("later",), artifact_dir="hl_later_paper")
    monkeypatch.setattr(registry_golden, "STRATEGY_REGISTRY", StrategyRegistry([*STRATEGY_REGISTRY, later]))
    clean = registry_golden.without_idle_later
    golden = {"w": {"hip3_paper": 0.3}, "rows": [{"name": "hip3_paper", "usd": 5.0}], "text": '{"hip3_paper": 0.3}'}

    idle = {
        "w": {"hip3_paper": 0.3, "later_paper": 0.0},
        "rows": [{"name": "later_paper", "usd": 0.0}, {"name": "hip3_paper", "usd": 5.0}],
        "text": '{"hip3_paper": 0.3, "later_paper": 0.0}',
    }
    assert clean(golden, idle) == golden

    # Money in the new strategy, a new entry of a recorded one and a changed value all reach the comparison.
    for changed in (
        {**golden, "w": {"hip3_paper": 0.3, "later_paper": 0.1}},
        {**golden, "w": {"hip3_paper": 0.3, "listing_short_paper": 0.0}},
        {**golden, "w": {"hip3_paper": 0.2, "later_paper": 0.0}},
        {**golden, "rows": [*golden["rows"], {"name": "later_paper", "usd": 1.0}]},
        {**golden, "rows": [*golden["rows"], {"name": "listing_short_paper", "usd": 0.0}]},
        {**golden, "text": '{"hip3_paper": 0.3, "later_paper": 0.1}'},
    ):
        assert clean(golden, changed) != golden
    assert registry_golden.recorded(("later", "hip3_paper", "later_paper")) == ("hip3_paper",)
