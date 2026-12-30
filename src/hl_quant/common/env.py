"""Typed environment access: one canonical parser plus the registry of shared runtime variables.

Parsing (stdlib only, never logs or returns a value it was not asked for):

* :func:`env_bool` — truthy ``{"1", "true", "yes", "on"}``, falsy ``{"0", "false", "no", "off"}``,
  case- and whitespace-insensitive. Unset **or blank** returns ``default`` (Docker Compose passes
  ``${VAR:-}`` as an empty string, and every pre-existing helper treated blank as "not set"), and
  any other value also returns ``default``.
* :func:`env_bool_strict` — the pre-existing fail-closed opt-in check, kept byte-for-byte for
  execution and money flags: unset/blank returns ``default``, otherwise only a truthy token is
  ``True`` and *anything else* (garbage included) is ``False``. Never route those flags through
  the lenient :func:`env_bool`, whose garbage-returns-default rule could enable a default-on flag.
* :func:`env_int` / :func:`env_float` — an unparsable (or non-finite) value returns ``default``;
  ``min`` / ``max`` clamp a parsed value.
* :func:`env_str` — the stripped value, or ``default`` when unset or blank.
* :func:`env_raw` — the value exactly as set, or ``default`` only when unset (never for a flag or a number).

Registry: every variable read in two or more modules has one typed accessor below (see
:data:`REGISTRY`); call sites use the accessor instead of ``os.environ``.
``tests/invariants/test_env_reads_ratchet.py`` keeps it that way: direct ``os.environ.get`` /
``os.getenv`` reads outside this module may only shrink, and a variable read directly in a second
module fails the build unless it is on the reviewed security allowlist there.

Deliberately **not** here (their own strict parsing stays at the call site): Testnet keys and
account addresses, ``HL_TESTNET_*`` execution limits, ``HL_ALLOW_MAINNET_MICRO_EXECUTION``
(``require_mainnet_execution_opt_in``), ``HL_TELEGRAM_*`` / ``TELEGRAM_*``, ``HL_AUTH_SECRET``,
``HL_ADMIN_WALLETS``, ``HL_METRICS_BEARER_TOKEN`` / ``HL_REQUIRE_METRICS_AUTH``, API and private
keys, and kill-switch / circuit-breaker / capital-loss / stop-watch flags.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path

TRUTHY: frozenset[str] = frozenset({"1", "true", "yes", "on"})
FALSY: frozenset[str] = frozenset({"0", "false", "no", "off"})


# --------------------------------------------------------------------------- canonical parsers


def env_bool(name: str, default: bool = False) -> bool:
    """Canonical boolean: truthy/falsy token, else ``default`` (unset, blank and garbage alike)."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    tok = raw.strip().lower()
    if tok in TRUTHY:
        return True
    if tok in FALSY:
        return False
    return default


def env_bool_strict(name: str, default: bool = False) -> bool:
    """Fail-closed flag for execution/money gates: unset/blank -> ``default``, else truthy only.

    Byte-for-byte the historical ``_env_flag`` (``scheduling.common`` / ``testnet_executor.config``
    / ``low_latency_daemon.shadow_ledger``): a garbage value is ``False`` even when ``default`` is
    ``True``, so a typo can only switch such a flag off, never on.
    """
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def env_raw(name: str, default: str) -> str:
    """The value exactly as set (blank stays blank), or ``default`` only when unset: for argv passed on verbatim."""
    return os.environ.get(name, default)


def env_str(name: str, default: str = "") -> str:
    """Stripped value, or ``default`` when unset or blank."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    val = raw.strip()
    return val if val else default


def _clamp(val: float, lo: float | None, hi: float | None) -> float:
    if lo is not None and val < lo:
        val = lo
    if hi is not None and val > hi:
        val = hi
    return val


def env_float(name: str, default: float, *, min: float | None = None, max: float | None = None) -> float:
    """Finite float, else ``default`` (unset, blank, unparsable, NaN/inf); clamped to ``min``/``max``."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
    except ValueError:
        return default
    if not math.isfinite(val):
        return default
    return _clamp(val, min, max)


def env_int(name: str, default: int, *, min: int | None = None, max: int | None = None) -> int:
    """Base-10 int, else ``default`` (unset, blank, unparsable); clamped to ``min``/``max``."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError:
        return default
    return int(_clamp(val, min, max))


def _env_finite_float_or_none(name: str) -> float | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        val = float(raw.strip())
    except ValueError:
        return None
    return val if math.isfinite(val) else None


# --------------------------------------------------------------------------- registry


@dataclass(frozen=True)
class EnvVar:
    """Introspection entry: name, kind, default and doc only — never the current value."""

    name: str
    kind: str
    default: str
    doc: str
    strict: bool = False


REGISTRY: tuple[EnvVar, ...] = (
    EnvVar("HL_BUILD_SHA", "str", "dev", "Deployed git SHA stamped into status, alerts and diagnostics."),
    EnvVar("HL_DATA_ROOT", "path", "", "Paper data root (``data/paper``); callers pick their own fallback."),
    EnvVar("HL_DATA_DIR", "path", "", "Data directory (``data``); callers pick their own fallback."),
    EnvVar("HL_WORKER_PLANE", "str", "", "Worker process plane (all/execution/batch), lower-cased."),
    EnvVar("HL_EXPOSE_ACCOUNT_ADDRESS", "bool", "false", "Show full account addresses in API payloads."),
    EnvVar("HL_MARKET_DATA_BUS_ENABLED", "bool", "false", "Carry sleeves read the shared market snapshot bus."),
    EnvVar("HL_ENABLE_SOFT_PERSISTENCE_ENTRY", "bool", "false", "Carry sleeves allow soft-persistence entries."),
    EnvVar("HL_XSEC_USE_RL_ENSEMBLE", "bool", "true", "XSec alpha book uses the RL ensemble config."),
    EnvVar("HL_XS_META_INCLUDE_PROMOTED_POOL", "bool", "true", "XS meta-combiner includes the promoted alpha pool."),
    EnvVar("HL_MICRO_ALPHA_ADAPTIVE_L2_CLIP", "bool", "false", "Micro-alpha clips child size to L2 depth."),
    EnvVar("HL_SPOT_PERP_ALLOW_BASELINE_CARRY", "bool", "false", "Spot-perp allows baseline-floor carry."),
    EnvVar("HL_MM_LIQUID_FALLBACK_ENABLED", "bool", "false", "MM universe falls back to liquid majors."),
    EnvVar("HL_MM_UNIFIED_UNIVERSE", "bool", "false", "Low-latency MM uses the unified MM universe."),
    EnvVar("HL_MM_FAST_SCRATCH_SEC", "float", "0", "MM fast-scratch inventory age in seconds (0 = off)."),
    EnvVar("HL_MM_MIN_BOOK_SPREAD_BPS", "float", "", "MM minimum book spread in bps; unset -> caller default."),
    EnvVar("HL_MM_TESTNET_SESSION_SEC", "int", "600", "Quoting time of one live Testnet MM session in seconds."),
    EnvVar("HL_ORDER_LEDGER_MAX_MB", "float", "", "Order-ledger rotation size in MB (wins over the next one)."),
    EnvVar("HL_LEDGER_MAX_DB_MB", "float", "", "Fallback order-ledger rotation size in MB."),
    EnvVar("UW_API_KEY", "str", "", "Unusual Whales REST API token for daily uw_feed_daily sync."),
    EnvVar("UNUSUAL_WHALES_API_TOKEN", "str", "", "Fallback Unusual Whales REST API token env var."),
    EnvVar("HL_UW_FEED_ENABLED", "bool", "true", "Enable daily Unusual Whales REST sync job when token is set."),
    EnvVar("HL_UW_MAX_TICKERS", "int", "40", "Max US equity tickers synced daily by uw_feed_daily."),
    EnvVar(
        "FINZDATA_API_KEY",
        "str",
        "",
        "FinzData REST/MCP API key (fz_...) for daily finzdata_feed_daily sync and market data.",
    ),
    EnvVar(
        "HL_FINZDATA_FEED_ENABLED",
        "bool",
        "false",
        "Enable opt-in daily FinzData REST sync job (finzdata_feed_daily) when key is set.",
    ),
    EnvVar(
        "HL_FINZDATA_MAX_TICKERS",
        "int",
        "40",
        "Max equity/ETF tickers synced daily by finzdata_feed_daily.",
    ),
    EnvVar(
        "HL_FINZDATA_PRIMARY_MARKET_FEED",
        "bool",
        "false",
        "Prefer FinzData over Yahoo Finance for forward-paper daily bars when FINZDATA_API_KEY is set.",
    ),
    EnvVar(
        "HL_ENABLE_TESTNET_EXECUTION",
        "bool",
        "false",
        "Testnet order execution opt-in (strict: only 1/true/yes/on enables).",
        strict=True,
    ),
    EnvVar("HL_AI_COUNCIL_ENABLED", "bool", "false", "Enable async AI Council LLM decision worker job."),
    EnvVar("HL_BACKUP_DIR", "str", "", "Directory of the daily data_backup copies, outside the data volume; unset = off."),
    EnvVar("HL_BACKUP_MAX_TOTAL_GB", "float", "10", "Disk space all data_backup copies may take, in GB."),
    EnvVar("HL_BACKUP_MIN_FREE_GB", "float", "5", "Free disk space data_backup must leave, in GB."),
    EnvVar("HL_ALLORA_NETWORK", "str", "testnet", "Allora network for read-only worker status (testnet/mainnet)."),
    EnvVar("HL_ALLORA_REST_URL", "str", "", "Optional Allora Cosmos REST base URL override (public endpoint)."),
    EnvVar(
        "HL_ALLORA_WATCH_ADDRESSES",
        "str",
        "",
        "Public Allora worker addresses (allo1..., BTC=allo1..., or JSON map) for read-only status.",
    ),
    EnvVar("HL_ALLORA_CACHE_TTL_S", "float", "60", "In-process cache TTL in seconds for /api/v1/allora/status."),
    EnvVar(
        "HL_ENABLE_DAILY_DIGEST",
        "bool",
        "false",
        "Enable daily 4-system Telegram digest job (NMR Hedge, Allora, CrowdCent, Numerai).",
    ),
    EnvVar(
        "HL_DIGEST_ALLORA_WINDOW_HOURS",
        "float",
        "24",
        "Lookback window in hours for Allora on-chain counts in the daily digest.",
    ),
    EnvVar(
        "HL_DIGEST_NUMERAI_CLASSIC_MODELS",
        "str",
        "",
        "Comma-separated public Numerai Classic (tournament=8) model names for daily digest.",
    ),
    EnvVar(
        "HL_DIGEST_NUMERAI_CRYPTO_MODELS",
        "str",
        "",
        "Comma-separated public Numerai Crypto (tournament=12) model names for daily digest.",
    ),
)


def describe_registry() -> list[dict[str, object]]:
    """Registry metadata for docs/diagnostics: name, kind, default, doc, strict — no values."""
    return [
        {"name": v.name, "kind": v.kind, "default": v.default, "doc": v.doc, "strict": v.strict}
        for v in REGISTRY
    ]


def build_sha(default: str = "dev") -> str:
    """``HL_BUILD_SHA`` stripped, or ``default`` when unset/blank."""
    return env_str("HL_BUILD_SHA", default)


def resolve_code_version(build_info_path: Path | None = None, *, fallback: str = "local") -> str:
    """Resolve deployed code SHA from ``HL_BUILD_SHA``, falling back to ``build-info.json``."""
    ver = (build_sha() or "").strip()
    if ver == "dev":
        ver = ""
    if not ver:
        try:
            bi_path = build_info_path or (Path(__file__).resolve().parents[3] / "build-info.json")
            if bi_path.is_file():
                bi_doc = json.loads(bi_path.read_text(encoding="utf-8"))
                if isinstance(bi_doc, dict):
                    ver = str(bi_doc.get("sha") or bi_doc.get("build_sha") or bi_doc.get("git_sha") or "").strip()
        except (OSError, ValueError):
            ver = ""
    return ver or fallback


def data_root() -> str | None:
    """``HL_DATA_ROOT`` stripped, or ``None`` when unset/blank."""
    return env_str("HL_DATA_ROOT") or None


def data_dir() -> str | None:
    """``HL_DATA_DIR`` stripped, or ``None`` when unset/blank."""
    return env_str("HL_DATA_DIR") or None


def worker_plane() -> str:
    """``HL_WORKER_PLANE`` stripped and lower-cased (``""`` when unset); callers validate it."""
    return env_str("HL_WORKER_PLANE").lower()


def expose_account_address() -> bool:
    """``HL_EXPOSE_ACCOUNT_ADDRESS``: API payloads show full account addresses (default off)."""
    return env_bool("HL_EXPOSE_ACCOUNT_ADDRESS", False)


def market_data_bus_enabled() -> bool:
    """``HL_MARKET_DATA_BUS_ENABLED``: carry sleeves read the shared snapshot bus (default off)."""
    return env_bool("HL_MARKET_DATA_BUS_ENABLED", False)


def soft_persistence_entry_enabled() -> bool:
    """``HL_ENABLE_SOFT_PERSISTENCE_ENTRY``: carry sleeves allow soft-persistence entries (default off)."""
    return env_bool("HL_ENABLE_SOFT_PERSISTENCE_ENTRY", False)


def xsec_use_rl_ensemble() -> bool:
    """``HL_XSEC_USE_RL_ENSEMBLE``: the XSec alpha book uses the RL ensemble (default on)."""
    return env_bool("HL_XSEC_USE_RL_ENSEMBLE", True)


def xs_meta_include_promoted_pool() -> bool:
    """``HL_XS_META_INCLUDE_PROMOTED_POOL``: the XS meta-combiner includes the promoted pool (default on)."""
    return env_bool("HL_XS_META_INCLUDE_PROMOTED_POOL", True)


def micro_alpha_adaptive_l2_clip(default: bool = False) -> bool:
    """``HL_MICRO_ALPHA_ADAPTIVE_L2_CLIP`` (default off; the scheduler passes ``default=True``)."""
    return env_bool("HL_MICRO_ALPHA_ADAPTIVE_L2_CLIP", default)


def spot_perp_allow_baseline_carry(default: bool = False) -> bool:
    """``HL_SPOT_PERP_ALLOW_BASELINE_CARRY`` (default off; the scheduler passes ``default=True``)."""
    return env_bool("HL_SPOT_PERP_ALLOW_BASELINE_CARRY", default)


def mm_liquid_fallback_enabled() -> bool:
    """``HL_MM_LIQUID_FALLBACK_ENABLED``: the MM universe falls back to liquid majors (default off)."""
    return env_bool("HL_MM_LIQUID_FALLBACK_ENABLED", False)


def mm_unified_universe(default: bool = False) -> bool:
    """``HL_MM_UNIFIED_UNIVERSE`` (default off; the daemon passes its YAML value as ``default``)."""
    return env_bool("HL_MM_UNIFIED_UNIVERSE", default)


def mm_fast_scratch_sec() -> float:
    """``HL_MM_FAST_SCRATCH_SEC``: finite and ``>= 0``, else ``0.0`` (off)."""
    val = _env_finite_float_or_none("HL_MM_FAST_SCRATCH_SEC")
    return val if (val is not None and val >= 0.0) else 0.0


def mm_min_book_spread_bps() -> float | None:
    """``HL_MM_MIN_BOOK_SPREAD_BPS`` as a finite float, or ``None``; callers apply sign/default rules."""
    return _env_finite_float_or_none("HL_MM_MIN_BOOK_SPREAD_BPS")


def mm_testnet_session_sec() -> int:
    """``HL_MM_TESTNET_SESSION_SEC``: the session's ``--duration-sec``; its job timeout follows it."""
    return int(env_float("HL_MM_TESTNET_SESSION_SEC", 600.0, min=1.0))


def order_ledger_max_db_mb(default: float) -> float:
    """``HL_ORDER_LEDGER_MAX_MB``, else ``HL_LEDGER_MAX_DB_MB``, else ``default`` (each finite and ``>= 0``)."""
    for name in ("HL_ORDER_LEDGER_MAX_MB", "HL_LEDGER_MAX_DB_MB"):
        val = _env_finite_float_or_none(name)
        if val is not None and val >= 0.0:
            return val
    return default


def testnet_execution_enabled() -> bool:
    """``HL_ENABLE_TESTNET_EXECUTION`` — strict opt-in: only ``1/true/yes/on`` (any case/space) enables."""
    return env_bool_strict("HL_ENABLE_TESTNET_EXECUTION", False)


def autopilot_hourly() -> bool:
    """``HL_AUTOPILOT_HOURLY``: the fund ticks every hour instead of every four (default off)."""
    return env_bool("HL_AUTOPILOT_HOURLY", False)


def stress_scanners_hourly() -> bool:
    """``HL_STRESS_SCANNERS_HOURLY``: the HyperEVM and liquidation scans run every hour (default off)."""
    return env_bool("HL_STRESS_SCANNERS_HOURLY", False)


def ai_council_enabled() -> bool:
    """``HL_AI_COUNCIL_ENABLED``: enable async AI Council LLM decision worker job (default off)."""
    return env_bool("HL_AI_COUNCIL_ENABLED", False)


def uw_api_key(environ: Mapping[str, str] | None = None) -> str:
    """``UW_API_KEY`` (fallback ``UNUSUAL_WHALES_API_TOKEN``): Unusual Whales REST token."""
    env = os.environ if environ is None else environ
    key = str(env.get("UW_API_KEY") or "").strip()
    return key or str(env.get("UNUSUAL_WHALES_API_TOKEN") or "").strip()


def uw_feed_enabled() -> bool:
    """``HL_UW_FEED_ENABLED``: enable daily Unusual Whales REST sync job (default on when key set)."""
    return env_bool("HL_UW_FEED_ENABLED", True)


def uw_max_tickers() -> int:
    """``HL_UW_MAX_TICKERS``: cap on US equity tickers synced daily by ``uw_feed_daily``."""
    raw = str(os.environ.get("HL_UW_MAX_TICKERS") or "40").strip()
    try:
        return max(10, int(raw))
    except ValueError:
        return 40


def finzdata_api_key(environ: Mapping[str, str] | None = None) -> str:
    """``FINZDATA_API_KEY``: FinzData REST/MCP API key (never logged or serialized)."""
    env = os.environ if environ is None else environ
    return str(env.get("FINZDATA_API_KEY") or "").strip()


def finzdata_feed_enabled(default: bool = False) -> bool:
    """``HL_FINZDATA_FEED_ENABLED``: enable opt-in daily FinzData REST sync job."""
    return env_bool("HL_FINZDATA_FEED_ENABLED", default)


def finzdata_max_tickers(default: int = 40) -> int:
    """``HL_FINZDATA_MAX_TICKERS``: cap on equity/ETF tickers synced daily by ``finzdata_feed_daily``."""
    return env_int("HL_FINZDATA_MAX_TICKERS", default, min=10, max=200)


def finzdata_primary_market_feed(default: bool = False) -> bool:
    """``HL_FINZDATA_PRIMARY_MARKET_FEED``: prefer FinzData over Yahoo Finance for daily bars."""
    return env_bool("HL_FINZDATA_PRIMARY_MARKET_FEED", default)


def crowdcent_daily_enabled(default: bool = False) -> bool:
    """``HL_ENABLE_CROWDCENT_DAILY``: enable daily CrowdCent ``hyperliquid-ranking`` submission job."""
    return env_bool("HL_ENABLE_CROWDCENT_DAILY", default)


def crowdcent_slot(default: int = 1) -> int:
    """``HL_CROWDCENT_SLOT``: target CrowdCent submission slot clamped to ``[1, 5]``."""
    return env_int("HL_CROWDCENT_SLOT", default, min=1, max=5)


def backup_dir() -> str:
    """``HL_BACKUP_DIR``: where ``data_backup`` keeps its copies (blank = the job is off)."""
    return env_str("HL_BACKUP_DIR")


def backup_max_total_gb() -> float:
    """``HL_BACKUP_MAX_TOTAL_GB``: disk space all copies may take together."""
    return env_float("HL_BACKUP_MAX_TOTAL_GB", 10.0, min=0.1)


def backup_min_free_gb() -> float:
    """``HL_BACKUP_MIN_FREE_GB``: free space a backup must leave on the disk."""
    return env_float("HL_BACKUP_MIN_FREE_GB", 5.0, min=0.5)


def allora_network() -> str:
    """``HL_ALLORA_NETWORK``: Allora network for read-only status (default ``testnet``)."""
    return env_str("HL_ALLORA_NETWORK", "testnet").lower()


def allora_rest_url() -> str:
    """``HL_ALLORA_REST_URL``: optional public Allora Cosmos REST base URL override."""
    return env_str("HL_ALLORA_REST_URL", "")


def allora_watch_addresses() -> str:
    """``HL_ALLORA_WATCH_ADDRESSES``: public Allora worker address list or JSON map."""
    return env_str("HL_ALLORA_WATCH_ADDRESSES", "")


def allora_cache_ttl_s() -> float:
    """``HL_ALLORA_CACHE_TTL_S``: in-process cache TTL in seconds for Allora status (default 60s)."""
    return env_float("HL_ALLORA_CACHE_TTL_S", 60.0, min=5.0, max=600.0)


def _split_csv_names(raw: str, *, max_items: int = 12) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for part in raw.split(","):
        name = part.strip()
        if not name or name in seen:
            continue
        seen.add(name)
        out.append(name)
        if len(out) >= max_items:
            break
    return tuple(out)


def daily_digest_enabled(default: bool = False) -> bool:
    """``HL_ENABLE_DAILY_DIGEST``: opt-in daily 4-system Telegram digest job (default off)."""
    return env_bool("HL_ENABLE_DAILY_DIGEST", default)


def digest_allora_window_hours(default: float = 24.0) -> float:
    """``HL_DIGEST_ALLORA_WINDOW_HOURS``: Allora lookback window in hours clamped to ``[1, 168]``."""
    return env_float("HL_DIGEST_ALLORA_WINDOW_HOURS", default, min=1.0, max=168.0)


def digest_numerai_classic_models() -> tuple[str, ...]:
    """``HL_DIGEST_NUMERAI_CLASSIC_MODELS``: comma-separated public Classic model names (max 12)."""
    return _split_csv_names(env_str("HL_DIGEST_NUMERAI_CLASSIC_MODELS", ""))


def digest_numerai_crypto_models() -> tuple[str, ...]:
    """``HL_DIGEST_NUMERAI_CRYPTO_MODELS``: comma-separated public Crypto model names (max 12)."""
    return _split_csv_names(env_str("HL_DIGEST_NUMERAI_CRYPTO_MODELS", ""))
