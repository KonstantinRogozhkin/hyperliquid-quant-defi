"""Split spec of ``hl_micro_alpha_paper.py`` into ``hl_quant.apps.micro_alpha`` (see ``split_monolith.py``).

Line numbers refer to ``src/hl_quant/hl_micro_alpha_paper.py`` as of main 4356412b (before the split).
"""

SOURCE = "src/hl_quant/hl_micro_alpha_paper.py"
SOURCE_REF = "4356412b"  # main before the split
FUNCTION = "run_micro_alpha_paper_tick"
PACKAGE = "hl_quant.apps.micro_alpha"
PACKAGE_DOC = "Micro-alpha paper sleeve: ``:00`` funding settlement and liquidation-wall bounce (formerly ``hl_quant.hl_micro_alpha_paper``)."
TICK_CLASS = "MicroAlphaTick"
CONTEXT_DOC = "State handed between the phases of one micro-alpha paper tick (formerly locals of one function)."


def SOURCE_TRANSFORM(src: str) -> str:  # noqa: N802 - spec hook
    """Unpack the qualified row in the loop body: a step loop needs a one-line header. Line numbers stay."""
    lines = src.splitlines()
    head = lines[2186:2201]
    assert head[0].strip() == "for (" and head[-1].strip() == ") in qual_micro:"
    names = [x.strip() for x in head[1:-1]]
    pad = " " * 12
    lines[2186:2201] = ["        for passed in qual_micro:", pad + "(", *(f"{pad}    {n}" for n in (f"{names[0]} {names[1]}", *names[2:])), pad + ") = passed"]
    return "\n".join(lines) + "\n"


# (unit, first line, last line, kind); kinds: prologue / phase / driverline / loophead / step, in execution order.
UNITS = [
    ("prologue", 1017, 1087, "prologue"),
    ("inputs", 1088, 1210, "phase"),
    ("book", 1212, 1292, "phase"),
    ("bounce_mark", 1294, 1358, "phase"),
    ("exits_setup", 1360, 1375, "phase"),
    ("exits_head", 1377, 1377, "loophead"),
    ("exit_timing", 1378, 1408, "step"),
    ("exit_stop", 1409, 1464, "step"),
    ("exit_due", 1465, 1493, "step"),
    ("exit_pnl", 1494, 1563, "step"),
    ("exit_booking", 1565, 1628, "step"),
    ("window", 1630, 1677, "phase"),
    ("if_can_open", 1678, 1678, "driverline"),
    ("screen_setup", 1679, 1696, "phase"),
    ("screen_head", 1697, 1697, "loophead"),
    ("screen_liquidity", 1698, 1822, "step"),
    ("screen_funding", 1823, 1877, "step"),
    ("screen_spread", 1878, 1966, "step"),
    ("screen_capture", 1967, 2047, "step"),
    ("screen_clip", 2048, 2177, "step"),
    ("open_setup", 2178, 2186, "phase"),
    ("open_head", 2187, 2187, "loophead"),
    ("open_admit", 2188, 2212, "step"),
    ("open_size", 2213, 2263, "step"),
    ("open_margin", 2264, 2288, "step"),
    ("open_booking", 2289, 2359, "step"),
    ("nav_guard", 2361, 2431, "phase"),
    ("bounce_close", 2433, 2513, "phase"),
    ("bounce_place", 2515, 2603, "phase"),
    ("finalize", 2605, 2733, "phase"),
]
STEP_LOOPS = [
    {
        "line": 1377,
        "cand_class": "SettlementExit",
        "functions": [("time_exit",), ("check_stop_loss",), ("decide_exit",), ("price_exit",), ("book_exit",)],
        "steps_name": "EXIT_STEPS",
        "loop_vars": ("coin", "spos"),
        "loop_var_types": ("str", "dict[str, Any]"),
        "doc": "One open ``:00`` settlement trade on its way out: values its steps share (formerly loop-body locals).",
    },
    {
        "line": 1697,
        "cand_class": "SettlementCandidate",
        "functions": [("screen_liquidity",), ("screen_funding",), ("screen_spread",), ("screen_capture",), ("size_clip",)],
        "steps_name": "SCREEN_STEPS",
        "loop_vars": ("r",),
        "loop_var_types": ("dict[str, Any]",),
        "doc": "One funding row checked for a ``:00`` entry: values its gates share (formerly loop-body locals).",
    },
    {
        "line": 2187,
        "cand_class": "SettlementEntry",
        "functions": [("admit_entry",), ("size_entry",), ("check_entry_margin",), ("book_entry",)],
        "steps_name": "ENTRY_STEPS",
        "loop_vars": ("passed",),
        "loop_var_types": ("tuple[Any, ...]",),
        "doc": "One screened coin on its way into the book: values its steps share (formerly loop-body locals).",
    },
]
PRECISE_LOCALS = True
CLOSERS: dict = {}
CLOSERS_CALLED_FROM: dict = {}

SIGNATURE_LINES = (991, 1016)


def SIGNATURE_REWRITE(line: str) -> str:  # noqa: N802 - spec hook
    return line.replace("= MicroAlphaPaperConfig(),", "= _DEFAULT_CONFIG,")


TICK_MODULE = "tick"
TICK_DOC = "One idempotent micro-alpha paper tick: inputs -> bounce marks -> :00 exits -> :00 entries -> NAV guard -> bounce orders -> commit."
TICK_PREAMBLE = [
    "# Module-level default (one frozen instance, as the former inline default argument).",
    "_DEFAULT_CONFIG = MicroAlphaPaperConfig()",
    "",
    "",
    "@serialized_tick",
]
DRIVER_INDENT = 4
DRIVER_LINES = [
    "collect_inputs(tk)",
    "open_book(tk)",
    "mark_bounce_orders(tk)",
    "close_settlements(tk)",
    "check_entry_window(tk)",
    "if not tk.exit_only and tk.entry_window_ok and tk.can_open_settlement:",
    "    screen_settlements(tk)",
    "    open_settlements(tk)",
    "apply_nav_guard(tk)",
    "close_bounce_positions(tk)",
    "place_bounce_orders(tk)",
]
AFTER_EPILOGUE = ["    return finalize_tick(tk)"]

# (module, module doc, function, units, function doc, kind, return annotation)
FUNCTIONS = [
    ("inputs", "Inputs of the tick: snapshot, on-chain walls and live maps, then the ledger's positions and idle-cash yield.",
     "collect_inputs", ["inputs"], "Load the snapshot, merge the live rows into it and normalize every live map to upper-case coins.", "phase", "None"),
    ("inputs", "", "open_book", ["book"],
     "Read the positions, keep backups for the NAV guard, accrue the Tier-0 yield and zero the tick counters.", "phase", "None"),
    ("bounce", "H2 liquidation-wall bounce: setup detection, resting ALO fills and marks, exits, new orders.",
     "mark_bounce_orders", ["bounce_mark"], "1. Fill resting orders the price has touched and mark open bounce positions.", "phase", "None"),
    ("bounce", "", "close_bounce_positions", ["bounce_close"],
     "4. Close positions on take-profit, stop-loss or time, cancel stale resting orders.", "phase", "None"),
    ("bounce", "", "place_bounce_orders", ["bounce_place"], "5. Rest new passive orders beyond the liquidation walls.", "phase", "None"),
    ("settlement_exits", "Exits of the ``:00`` settlement trades: timing, dynamic stop, realized PnL and booking.",
     "time_exit", ["exit_timing"], "How long the trade is held, whether it crossed ``:00`` and whether it timed out.", "step", "Flow"),
    ("settlement_exits", "", "check_stop_loss", ["exit_stop"], "Dynamic stop-loss on the net result of price, hedge, funding and fees.", "step", "Flow"),
    ("settlement_exits", "", "decide_exit", ["exit_due"], "Hold the trade until its window, its horizon and a fresh price allow the exit.", "step", "Flow"),
    ("settlement_exits", "", "price_exit", ["exit_pnl"], "Price, hedge, funding and fee legs of the round trip.", "step", "Flow"),
    ("settlement_exits", "", "book_exit", ["exit_booking"], "Book the closed trade: counters, timeline, loss cooldown, trade row.", "step", "Flow"),
    ("settlement_exits", "", "close_settlements", ["exits_setup", "exits_head"],
     "2. Close ``:00`` trades: the signal comes from history, the PnL from the later mark and the settled funding.", "driver", "None"),
    ("settlement_screen", "Entry gates of the ``:00`` settlement sleeve: from the entry window to the clip size of each coin.",
     "check_entry_window", ["window"], "Whether the clock and the age of the data allow new ``:00`` entries.", "phase", "None"),
    ("settlement_screen", "", "screen_liquidity", ["screen_liquidity"], "Blocked and cooling coins, stale rows, OI floor and tier, L2 slippage.", "step", "Flow"),
    ("settlement_screen", "", "screen_funding", ["screen_funding"], "Live funding side and size, asymmetric APR floors.", "step", "Flow"),
    ("settlement_screen", "", "screen_spread", ["screen_spread"], "Spread cap and the funding-over-spread EV hurdle; wide spreads shrink the slot.", "step", "Flow"),
    ("settlement_screen", "", "screen_capture", ["screen_capture"], "Expected capture after fees, hedge funding and hedge costs.", "step", "Flow"),
    ("settlement_screen", "", "size_clip", ["screen_clip"], "Signal-to-noise gate and the clip that the L2 book can take.", "step", "Flow"),
    ("settlement_screen", "", "screen_settlements", ["screen_setup", "screen_head"], "Collect the coins that pass every ``:00`` entry gate.", "driver", "None"),
    ("settlement_entries", "Opening ``:00`` settlement trades from the screened coins.",
     "admit_entry", ["open_admit"], "Free slots, never at or after ``:00``, one trade per coin and settlement hour.", "step", "Flow"),
    ("settlement_entries", "", "size_entry", ["open_size"], "Clip, entry fee, beta hedge leg and the margin both legs lock.", "step", "Flow"),
    ("settlement_entries", "", "check_entry_margin", ["open_margin"], "Keep the free-cash floor after the margin and the entry fee.", "step", "Flow"),
    ("settlement_entries", "", "book_entry", ["open_booking"], "Book the entry: position, dedup key, trade row.", "step", "Flow"),
    ("settlement_entries", "", "open_settlements", ["open_setup", "open_head"],
     "Rank the screened coins and open trades while slots and free cash last.", "driver", "None"),
    ("nav_guard", "Bounded NAV sanity guard of the micro-alpha tick.",
     "apply_nav_guard", ["nav_guard"], "3. Clamp an anomalous NAV jump until it persists for an hour: the tick's bookings are rolled back.", "phase", "None"),
    ("finalize", "End of tick: equity, Tier-0 sweep, drawdown, tick row and atomic commit.",
     "finalize_tick", ["finalize"], "6. Settle equity, idle-cash sweep and drawdown, then commit the ledger atomically.", "phase", "dict[str, Any]"),
]

# (module, module doc, [top-level names moved verbatim])
HELPERS = [
    ("config", "Micro-alpha paper sleeve configuration.",
     ["NAV_GUARD_CONFIRM_MS", "FILL_ACTIONS", "HOURS_PER_YEAR", "MicroAlphaPaperConfig", "_adaptive_l2_clip_env_enabled"]),
    ("l2_depth", "L2 book depth of one clip: parsing, VWAP slippage, the largest clip under a slippage cap.",
     ["_extract_l2_levels", "_compute_l2_book_slip_bps", "_find_adaptive_l2_clip"]),
    ("accounting", "Pure accounting of the sleeve: locked margin, reserve sweep, summary, drawdown, trimmed Sharpe.",
     ["_f", "_opt_f", "_int_safe", "_resolve_reserve_sweep_config", "_compute_locked_margin_usd", "compute_sharpe_ex_outliers",
      "build_summary", "_update_dd_and_leverage"]),
    ("state", "Ledger state of the micro-alpha sleeve: load, migrate and sanitize.",
     ["_sanitize_bounce_position", "_sanitize_settlement_position", "_load_or_init_state"]),
    ("snapshot", "Liquidation-wall and funding snapshots the tick reads from disk or from its caller.",
     ["_to_dict", "default_snapshot_candidates", "_load_snapshot", "_load_onchain_h2_clusters"]),
    ("volatility", "Beta to the hedge coin, 18-minute residual volatility and the slot scale it implies.",
     ["compute_beta_and_residual_vol_18m_bps", "compute_settlement_residual_vol_scale"]),
    ("bounce", "H2 liquidation-wall bounce: setup detection, resting ALO fills and marks, exits, new orders.", ["detect_h2_bounce_setup"]),
    ("reports", "Markdown and Telegram reports of one tick.",
     ["format_micro_alpha_paper_markdown", "format_micro_alpha_paper_telegram_rich_html"]),
]

FIELD_TYPES = {
    "state": "dict[str, Any]",
    "ts_ms": "int",
    "prev_ms": "int",
    "entries_halted": "bool",
    "eff_adaptive_l2_enabled": "bool",
    "eff_min_adaptive_scale": "float",
    "eff_min_adaptive_usd": "float",
}
LIST_FIELDS = {"qual_micro": "list[tuple[Any, ...]]"}
# Canonical v2 modules instead of the flat root shims (layer rule 13); the shims re-export the same objects.
IMPORT_OVERRIDES = {
    **{n: f"from hl_quant.diagnostics.telemetry.recording import {n}" for n in ("record_gate_rejection", "finalize_closed_position_timeline")},
    **{n: f"from hl_quant.autopilot.treasury import {n}" for n in ("compute_treasury_auto_sweep", "apply_treasury_auto_sweep_to_state")},
    "note_degraded": "from hl_quant.common.degradation import note_degraded",
}
TEXT_REPLACEMENTS = {
    # New modules may not swallow errors silently (``test_http_and_except_ratchet.py``): count the skipped rows.
    "        except (TypeError, ValueError, KeyError, IndexError):\n            continue\n":
        "        except (TypeError, ValueError, KeyError, IndexError) as exc:\n"
        "            note_degraded(__name__, \"l2_level\", exc)\n            continue\n",
    "            except Exception:\n                continue\n":
        "            except Exception as exc:\n                note_degraded(__name__, \"read_snapshot\", exc)\n                continue\n",
    "from hl_quant.hl_telemetry_diagnostics import stamp_strategy_tick_artifacts":
        "from hl_quant.diagnostics.telemetry.recording import stamp_strategy_tick_artifacts",
    # The set only serves ``open_settlements``, which has already run: the rebinding was dead code.
    "tk.seen_settlements, seen_settlement_set = seen_settlements_backup, set(seen_settlements_backup)":
        "tk.seen_settlements = seen_settlements_backup",
}
FACADE_NOTE = """The implementation lives in ``hl_quant.apps.micro_alpha``; this module re-exports its former names.
The package modules call each other directly, so patching a name here does not reach the tick internals:
tests replace a name everywhere with ``tests.micro_alpha_patching.patch_micro_alpha``."""
