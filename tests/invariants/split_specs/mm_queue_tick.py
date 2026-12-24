"""Split spec of ``run_mm_paper_queue_tick`` into ``hl_quant.apps.mm_as.queue`` (see ``split_monolith.py``).

Line numbers refer to ``src/hl_quant/hl_mm_avellaneda_stoikov.py`` after ``SOURCE_TRANSFORM``.
"""

import ast

SOURCE = "src/hl_quant/hl_mm_avellaneda_stoikov.py"
SOURCE_REF = "03a23f8"  # main after #450: helpers already in apps/mm_as, tick still whole
PARTIAL = True  # the module keeps the Testnet sessions and the WS paper loop
FUNCTION = "run_mm_paper_queue_tick"
PACKAGE = "hl_quant.apps.mm_as.queue"
PACKAGE_DOC = "The MM paper queue tick (formerly one function of ``hl_quant.hl_mm_avellaneda_stoikov``)."
TICK_CLASS = "QueueTick"
CAND_CLASS = "CoinQuote"
CONTEXT_DOC = "State handed between the phases of one MM paper queue tick (formerly locals of one function)."


def SOURCE_TRANSFORM(src: str) -> str:  # noqa: N802 - spec hook
    """Inline ``_quote_and_settle_coin``: a nested function defined and called once per loop iteration.

    It took no arguments and returned nothing; it only existed to keep pyright fast. The names it shares
    with the enclosing function were all declared ``nonlocal``, so the inlined body binds the same variables.
    """
    lines = src.split("\n")
    fn = next(n for n in ast.parse(src).body if getattr(n, "name", "") == FUNCTION)
    inner = next(n for n in ast.walk(fn) if isinstance(n, ast.FunctionDef) and n.name == "_quote_and_settle_coin")
    call = next(
        n for n in ast.walk(fn)
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and getattr(n.value.func, "id", "") == inner.name
    )
    assert isinstance(inner.body[0], ast.Nonlocal)
    start = inner.lineno
    while lines[start - 2].lstrip().startswith("#"):
        start -= 1
    body = [ln[4:] if ln.strip() else ln for ln in lines[inner.body[1].lineno - 1:inner.end_lineno]]
    return "\n".join(lines[: start - 1] + body + lines[call.end_lineno:])


# (unit, first line, last line, kind); kinds: prologue / driverline / phase / loophead / step / epilogue, in execution order.
UNITS = [
    ("prologue", 2596, 2674, "prologue"),
    ("try_line", 2675, 2675, "driverline"),
    ("universe", 2676, 2766, "phase"),
    ("loophead", 2767, 2767, "loophead"),
    ("step_backfill", 2768, 2870, "step"),
    ("step_book", 2871, 2917, "step"),
    ("step_floors", 2918, 2995, "step"),
    ("step_tkan", 2996, 3073, "step"),
    ("step_risk", 3074, 3173, "step"),
    ("step_quote", 3174, 3217, "step"),
    ("step_gates", 3218, 3262, "step"),
    ("step_fills", 3263, 3364, "step"),
    ("step_inventory", 3365, 3439, "step"),
    ("step_curve", 3440, 3512, "step"),
    ("step_learning", 3513, 3531, "step"),
    ("step_lifetime", 3532, 3654, "step"),
    ("step_commit", 3655, 3829, "step"),
    ("finally", 3830, 3832, "epilogue"),
    ("publish", 3833, 3981, "phase"),
]
STEP_LOOP_LINE = 2767
LOOP_VAR = None
CLOSERS: dict = {}
CLOSERS_CALLED_FROM: dict = {}

SIGNATURE_LINES = (2568, 2595)


def SIGNATURE_REWRITE(line: str) -> str:  # noqa: N802 - spec hook
    return line


TICK_MODULE = "tick"
TICK_DOC = "One passive MM paper queue tick: universe -> per-coin quote, simulated fills and accounting -> publish."
DRIVER_INDENT = 4
DRIVER_LINES = ["try:", "    select_universe(tk)", "    quote_universe(tk)"]
AFTER_EPILOGUE = ["    return publish_tick(tk)"]

# (module, module doc, function, units, function doc, kind, return annotation)
FUNCTIONS = [
    ("coins", "Which coins the tick evaluates: the active universe, held leftovers and liquid fallbacks.",
     "select_universe", ["universe"], "Discover or take the requested coins and resolve the active MM universe.", "phase", "None"),
    ("coins", "", "backfill_fallback", ["step_backfill"],
     "End of the queue: stop, or add one healthy liquid fallback when too few coins still quote.", "step", "Flow"),
    ("coins", "", "take_next_coin", ["step_book"], "Take the next coin, its fee-adjusted parameters and its book.", "step", "Flow"),
    ("signals", "Inputs of one coin's quote: spread floors, lead-lag, T-KAN, volatility, toxicity and funding.",
     "compute_floors", ["step_floors"], "Calibration, CEX lead-lag, minimal half-spread floors and the book snapshot.", "step", "Flow"),
    ("signals", "", "update_tkan", ["step_tkan"], "Online T-KAN tilt with its alpha-decay monitor.", "step", "Flow"),
    ("signals", "", "assess_risk", ["step_risk"],
     "Funding overlay, adverse-markout pause, realized volatility, session throttle and signed VPIN.", "step", "Flow"),
    ("quoting", "The coin's quotes, the reasons not to quote, and the simulated fills.",
     "quote_coin", ["step_quote"], "Avellaneda-Stoikov quotes and their distances from mid.", "step", "Flow"),
    ("quoting", "", "resolve_pause", ["step_gates"], "Toxic eviction and the pause reason of the coin.", "step", "Flow"),
    ("quoting", "", "simulate_fills", ["step_fills"], "Price move since the last tick, simulated fills, their markout and funding.", "step", "Flow"),
    ("accounting", "Inventory, P&L, markout curve and quote-lifetime accounting of one coin.",
     "update_inventory", ["step_inventory"], "New inventory and the coin's P&L of this tick.", "step", "Flow"),
    ("accounting", "", "update_markout_curve", ["step_curve"], "Fill counts, multi-horizon markouts and cumulative P&L components.", "step", "Flow"),
    ("accounting", "", "update_online_estimates", ["step_learning"], "EWMA markout and arrival intensity.", "step", "Flow"),
    ("accounting", "", "track_quote_lifetime", ["step_lifetime"], "Measured quote lifetimes, uptime and T-KAN warm-up.", "step", "Flow"),
    ("coin_row", "The coin's row in ``summary.json``.",
     "commit_coin", ["step_commit"], "Mature the 60s markouts, update the challengers and write the coin's summary row.", "step", "Flow"),
    ("tick", TICK_DOC, "quote_universe", ["loophead"], "Evaluate the queue coin by coin; the queue may grow with fallbacks.", "driver", "None"),
    ("publish", "End of tick: toxicity buckets, equity, the synced universe file and the atomic state flush.",
     "publish_tick", ["publish"], "Aggregate the coins, sync ``hl_mm_universe.json`` and flush the paper state.", "phase", "dict[str, Any]"),
]
STEP_FUNCTIONS = [
    ("backfill_fallback",), ("take_next_coin",), ("compute_floors",), ("update_tkan",), ("assess_risk",), ("quote_coin",),
    ("resolve_pause",), ("simulate_fills",), ("update_inventory",), ("update_markout_curve",), ("update_online_estimates",),
    ("track_quote_lifetime",), ("commit_coin",),
]
HELPERS: list = []

FIELD_TYPES = {
    "params": "ASParams",
    "cur_build_sha": "str",
    "horizon_s": "float",
    "http_client": "httpx.Client | None",
    "obs_utc": "str",
    "out_dir": "Path",
    "own_client": "bool",
    "prev_obs_ms": "int",
    "tick_pnl_total": "float",
    "tick_session_bucket": "str",
    "toxic_eviction_enabled": "bool",
    "ts_ms": "int",
}
LIST_FIELDS: dict = {}
# Canonical v2 modules instead of the flat root shims (layer rule 13); the shims re-export the same objects.
IMPORT_OVERRIDES = {
    "_canonicalize_coin": "from hl_quant.domain.instruments import canonicalize_coin as _canonicalize_coin",
    "HIP3_GROWTH_MAKER_FEE_BPS": "from hl_quant.domain.instruments import HIP3_GROWTH_MAKER_FEE_BPS",
    "is_hip3_growth_market": "from hl_quant.domain.instruments import is_hip3_growth_market",
    "is_crypto_dvol_sensitive_coin": "from hl_quant.domain.instruments import is_crypto_dvol_sensitive_coin",
    "Mapping": "from collections.abc import Mapping",
    "Sequence": "from collections.abc import Sequence",
}
TEXT_REPLACEMENTS = {
    "from hl_quant.hl_diagnostics_doctor import compute_config_hash, current_build_sha":
        "from hl_quant.diagnostics.standards import compute_config_hash, current_build_sha",
}
