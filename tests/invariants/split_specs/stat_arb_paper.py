"""Split spec of ``hl_stat_arb_paper.py`` into ``hl_quant.apps.stat_arb`` (see ``split_monolith.py``).

Line numbers refer to ``src/hl_quant/hl_stat_arb_paper.py`` as of main 0af788e (before the split).
"""

SOURCE = "src/hl_quant/hl_stat_arb_paper.py"
SOURCE_REF = "0af788e"  # main before the split
FUNCTION = "_run_stat_arb_paper_tick_locked"
PACKAGE = "hl_quant.apps.stat_arb"
PACKAGE_DOC = "HyperCore stat-arb pairs paper sleeve (formerly ``hl_quant.hl_stat_arb_paper``)."
TICK_CLASS = "StatArbTick"
CAND_CLASS = "StatArbCandidate"
CONTEXT_DOC = "State handed between the phases of one stat-arb paper tick (formerly locals of one function)."

# (unit, first line, last line, kind); kinds: prologue / phase / driverline / step / epilogue, in execution order.
UNITS = [
    ("prologue", 1540, 1711, "prologue"),
    ("signals", 1712, 1899, "phase"),
    ("mtm", 1900, 1965, "phase"),
    ("nav_guard", 1966, 2025, "phase"),
    ("if_not_nav_guard", 2026, 2026, "driverline"),
    ("exits", 2027, 2498, "phase"),
    ("entries_setup", 2499, 2532, "phase"),
    ("loophead", 2533, 2533, "loophead"),
    ("step_screen", 2534, 2757, "step"),
    ("step_assess", 2758, 2944, "step"),
    ("step_size", 2945, 2974, "step"),
    ("step_open", 2975, 3117, "step"),
    ("epilogue", 3118, 3121, "epilogue"),
    ("settle", 3122, 3327, "phase"),
]
STEP_LOOP_LINE = 2533
LOOP_VAR = "s"
LOOP_VAR_TYPE = "dict[str, Any]"
CLOSERS: dict = {}
CLOSERS_CALLED_FROM: dict = {}

SIGNATURE_LINES = (1523, 1539)


def SIGNATURE_REWRITE(line: str) -> str:  # noqa: N802 - spec hook
    return line


TICK_MODULE = "tick"
TICK_DOC = "One idempotent stat-arb pairs paper tick: candles -> signals -> MTM -> NAV guard -> exits -> entries -> settle."
DRIVER_INDENT = 8
DRIVER_LINES = [
    "build_signals(tk)",
    "mark_positions(tk)",
    "apply_nav_guard(tk)",
    "if not tk.nav_guard_triggered:",
    "    evaluate_exits(tk)",
    "    allocate_pairs(tk)",
]
AFTER_EPILOGUE = ["    return settle_tick(tk)"]

# (module, module doc, function, units, function doc, kind, return annotation)
FUNCTIONS = [
    ("signals", "Pair signals: z-score, OU half-life, stationarity, rolling spread vol, cointegration stats.",
     "build_signals", ["signals"], "Build the per-pair signal rows (z-score, half-life, ADF / Hurst, spread vols).", "phase", "None"),
    ("valuation", "Mark-to-market and funding accrual of open pairs, then the bounded NAV sanity guard.",
     "mark_positions", ["mtm"], "1. Mark open pairs to market and accrue directional funding.", "phase", "None"),
    ("valuation", "", "apply_nav_guard", ["nav_guard"],
     "2. Clamp an anomalous NAV jump until confirmed; idle-cash yield and treasury pull-back.", "phase", "None"),
    ("exits", "Exits: cross-margin liquidation, stops, time-stop, mean reversion, cointegration / vol-jump, cap trims, partial TP.",
     "evaluate_exits", ["exits"], "3. Evaluate exits of the open pairs.", "phase", "None"),
    ("candidates", "Entry gates of one candidate pair before the model and sizing checks.",
     "screen_candidate", ["step_screen"],
     "Slots, cooldown, blacklist, OI / impact, off-hours, cluster and coin caps, z bands, hook, drift and breakout filters.",
     "step", "Flow"),
    ("sizing", "Model checks and sizing of one candidate pair.",
     "assess_candidate", ["step_assess"],
     "Half-life, stationarity / reversion probability, take-profit cost, vol-parity slot size and funding drag.",
     "step", "Flow"),
    ("sizing", "", "size_candidate", ["step_size"], "Notional caps, beta-neutral legs and the free-cash margin check.", "step", "Flow"),
    ("entries", "Opening new pairs: the candidate loop and the open of one pair.",
     "open_pair", ["step_open"], "Quote both legs, net against open exposure, book the entry.", "step", "Flow"),
    ("entries", "", "allocate_pairs", ["entries_setup", "loophead"],
     "4. Rank the signals and open new pairs on |z| >= entry_z (skipped on intrahour exit_only ticks).", "driver", "None"),
    ("settlement", "End of tick: treasury sweep, margin, equity, state update, tick row and atomic commit.",
     "settle_tick", ["settle"], "5. Settle the tick and commit the ledger atomically.", "phase", "dict[str, Any]"),
]
STEP_FUNCTIONS = [("screen_candidate",), ("assess_candidate",), ("size_candidate",), ("open_pair",)]

# (module, module doc, [top-level names moved verbatim])
HELPERS = [
    ("config", "Stat-arb paper sleeve configuration, pair universes and coin clusters.",
     ["_f", "HL_INFO_URL", "NAV_GUARD_CONFIRM_MS", "_XSEC_CACHE_SAFE_LOOKBACK_HOURS", "DEFAULT_PAIRS", "WAVE2_OOS_PAIRS",
      "HIP3_GROWTH_PAIRS", "STAT_ARB_V3_ULTRA_LIQ_PAIRS", "STAT_ARB_V3_BLACKLISTED_PAIRS", "COIN_CLUSTERS", "pair_cluster",
      "StatArbPaperConfig"]),
    ("models", "Pair statistics: Kalman hedge ratio, ADF, Hurst, z-scores, OU half-life, vol scaling, reversion probability.",
     ["MeanReversionProbabilityModel", "DEFAULT_REVERSION_PROB_MODEL", "compute_btc_vol_regime", "compute_kalman_hedge_ratio",
      "compute_adf_tstat", "compute_hurst_exponent", "compute_pair_zscore", "compute_pair_prev_zscore",
      "compute_pair_half_life_hours", "compute_spread_vol_jump_ratio", "compute_vol_scaled_slot_scale",
      "compute_vol_parity_notional_usd", "compute_single_leg_breakout_divergence"]),
    ("state", "Ledger state of the stat-arb paper sleeve: load and sanitize.", ["_sanitize_stat_arb_position", "_load_or_init_state"]),
    ("market", "Hourly candle closes (Hyperliquid, extended history cache).",
     ["_fetch_extended_hist_candles", "_fetch_hourly_closes_by_ts", "_fetch_hourly_closes"]),
    ("execution", "Passive ALO quotes and L2 slippage for the two legs of a pair.",
     ["_blocked_passive_quote", "_effective_leg_maker_fee_bps", "_estimate_l2_book_slippage_bps", "_quote_alo_pair_legs"]),
    ("tick", "One idempotent stat-arb pairs paper tick: candles -> signals -> MTM -> NAV guard -> exits -> entries -> settle.",
     ["run_stat_arb_paper_tick"]),
]

FIELD_TYPES = {
    "cfg": "StatArbPaperConfig",
    "state": "dict[str, Any]",
    "state_dir": "Path",
    "ts_ms": "int",
    "prev_ms": "int",
    "prev_risk_ms": "int",
    "prev_idle_ms": "int",
    "exit_only": "bool",
    "obs_utc": "str",
    "eff_data_root": "Path",
    "eff_tier0_apr": "float",
    "info_url": "str",
}
LIST_FIELDS: dict = {}
# Canonical v2 modules instead of the flat root shims (layer rule 13); the shims re-export the same objects.
IMPORT_OVERRIDES = {
    **{n: f"from hl_quant.diagnostics.telemetry.recording import {n}" for n in (
        "stamp_strategy_tick_artifacts", "record_gate_rejection", "finalize_closed_position_timeline", "update_position_excursion")},
    **{n: f"from hl_quant.autopilot.treasury import {n}" for n in (
        "accrue_treasury_yield", "compute_treasury_auto_sweep", "apply_treasury_auto_sweep_to_state")},
}
TEXT_REPLACEMENTS = {
    "from hl_quant.hl_telemetry_diagnostics import stamp_strategy_tick_artifacts":
        "from hl_quant.diagnostics.telemetry.recording import stamp_strategy_tick_artifacts",
}
FACADE_NOTE = """The implementation lives in ``hl_quant.apps.stat_arb``; this module re-exports its former names.
The package modules call each other directly, so patching a name here only changes what callers
that go through this module see (the CLI's ``sa.run_stat_arb_paper_tick``), not the tick internals."""
FACADE_EXTRA = ["import httpx  # noqa: F401  (tests patch ``sa.httpx.Client``)", ""]
