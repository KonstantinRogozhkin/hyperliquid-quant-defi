"""Settings of the worker that hold a value nobody can read.

What happens to such a value depends on the setting:

* a flag takes the default in code, for several flags the opposite of production (``docker-compose.dokploy.yml``);
* a number that goes to a job as an argument is replaced by the production default (:func:`argv_number`): the job's
  CLI would reject it, and with it a job that only closes positions;
* a Testnet number goes through as written: the executor and the market maker refuse to trade on it themselves
  (``risk.testnet_limits``), the watchdog goes on reducing.

The worker checks its settings once, when it starts, and names the bad ones with the consequence in the log and in
its status file (``env_unreadable``; the public API shows only how many there are, ``env_unreadable_count``). It
starts anyway, because a typo in the digest must not stop the fund.

Only names are reported, never values: a value in the wrong field may be a secret. Every ``HL_*`` name and key of
the worker in the compose file is listed here exactly once (``tests/test_worker_env_check.py``).
"""

from __future__ import annotations

from collections.abc import Mapping
import math
import sys

from hl_quant.common.degradation import warn_degraded
from hl_quant.common.env import FALSY, TRUTHY, env_str
from hl_quant.risk.testnet_limits import TESTNET_LIMIT_BOUNDS, UnreadableLimitError, bounded_limit, number_or_nan

FLAGS: frozenset[str] = frozenset(
    {
        "HL_AI_COUNCIL_ENABLED",
        "HL_AI_COUNCIL_EVENT_DRIVEN",
        "HL_AUTOPILOT_ENFORCE_READINESS_CAPS",
        "HL_AUTOPILOT_HOURLY",
        "HL_CEX_DEX_CANARY_DRY",
        "HL_ENABLE_CROWDCENT_DAILY",
        "HL_ENABLE_DAILY_DIGEST",
        "HL_ENABLE_METAMODEL_PAPER",
        "HL_ENABLE_SOFT_PERSISTENCE_ENTRY",
        "HL_ENABLE_TESTNET_EXECUTION",
        "HL_FINZDATA_FEED_ENABLED",
        "HL_FINZDATA_PRIMARY_MARKET_FEED",
        "HL_LIVE_STOP_WATCH",
        "HL_MICRO_ALPHA_ADAPTIVE_L2_CLIP",
        "HL_MM_TESTNET_LIVE",
        "HL_SPOT_PERP_ALLOW_BASELINE_CARRY",
        "HL_TELEGRAM_AI_ENABLED",
        "HL_TELEGRAM_ENABLED",
        "HL_TELEGRAM_HUMANIZE",
        "HL_USE_XS_META_COMBINER",
        "HL_UW_FEED_ENABLED",
        "HL_WORKER_BOOTSTRAP_READONLY",
        "HL_XS_META_INCLUDE_PROMOTED_POOL",
    }
)
# Numbers with their production defaults.
INTEGERS: Mapping[str, str] = {
    "HL_CROWDCENT_SLOT": "1",
    "HL_FINZDATA_MAX_TICKERS": "40",
    "HL_LIQ_TOP_FUNDING_COINS": "20",
    "HL_LIQ_TOP_WHALES": "60",
    "HL_PAPER_MAX_COINS": "35",
    "HL_SETTLEMENT_MAX_COINS": "35",
    "HL_UW_MAX_TICKERS": "40",
}
NUMBERS: Mapping[str, str] = {
    "HL_BACKUP_MAX_TOTAL_GB": "10",
    "HL_BACKUP_MIN_FREE_GB": "5",
    "HL_DIGEST_ALLORA_WINDOW_HOURS": "24",
    "HL_MM_CALIBRATION_SEC": "300",
    "HL_MM_TESTNET_MAX_DD_PCT": "5",
    "HL_MM_TESTNET_MIN_BOOK_SPREAD_BPS": "0",
    "HL_MM_TESTNET_SESSION_SEC": "600",
    "HL_ORDER_LEDGER_MAX_MB": "50",
    "HL_SPOT_PERP_HLP_RESERVE_SHARE": "0.0",
    "HL_SPOT_PERP_IDLE_SWEEP_MAX_HLP_SHARE": "0.0",
    "HL_SPOT_PERP_MAX_HLP_RESERVE_SHARE": "0.05",
    "HL_STAT_ARB_MAX_LOSS_VOL_MULT": "1.8",
    "HL_TELEGRAM_AI_TIMEOUT_S": "20",
    "HL_TESTNET_MAX_ALT_WEIGHT": "0.08",
    "HL_TESTNET_MAX_CAPITAL_LOSS_PCT": "",
    "HL_TESTNET_MAX_CHILD_USD": "250",
    "HL_TESTNET_MIN_ENTRY_DAY_VOL_USD": "50000000",
    "HL_TESTNET_MIN_ENTRY_OI_USD": "15000000",
    "HL_TESTNET_MIN_TOP5_DEPTH_USD": "500",
    "HL_WORKER_STARTUP_CATCHUP_MIN": "20",
}
CHOICES: Mapping[str, frozenset[str]] = {
    "HL_ALLORA_NETWORK": frozenset({"mainnet", "testnet"}),
    "HL_TESTNET_LIQUIDITY_CTX_SOURCE": frozenset({"mainnet", "testnet"}),
}
# Never looked at: secrets, addresses, lists, model names. Nothing here has a value that is plainly unreadable.
FREE_TEXT: frozenset[str] = frozenset(
    {
        "ANTHROPIC_API_KEY",
        "CROWDCENT_API_KEY",
        "DEFILLAMA_API_KEY",
        "FINZDATA_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "HL_AI_COUNCIL_ANTHROPIC_API_KEY",
        "HL_AI_COUNCIL_CLAUDE_MODEL",
        "HL_AI_COUNCIL_GEMINI_API_KEY",
        "HL_AI_COUNCIL_GEMINI_BACKEND",
        "HL_AI_COUNCIL_GEMINI_CLI_MODEL",
        "HL_AI_COUNCIL_GEMINI_MODEL",
        "HL_AI_COUNCIL_GPT_MODEL",
        "HL_AI_COUNCIL_OPENAI_API_KEY",
        "HL_ALLORA_REST_URL",
        "HL_ALLORA_WATCH_ADDRESSES",
        "HL_DIGEST_NUMERAI_CLASSIC_MODELS",
        "HL_DIGEST_NUMERAI_CRYPTO_MODELS",
        "HL_MM_CALIBRATION_COINS",
        "HL_MM_COINS",
        "HL_MM_TESTNET_ACCOUNT_ADDRESS",
        "HL_MM_TESTNET_COINS",
        "HL_MM_TESTNET_PRIVATE_KEY",
        "HL_MM_TESTNET_SUBACCOUNT",
        "HL_SETTLEMENT_INTERVAL",
        "HL_SNAPSHOT_COINS",
        "HL_TELEGRAM_AI_BASE_URL",
        "HL_TELEGRAM_AI_MODEL",
        "HL_TELEGRAM_AI_PROVIDER",
        "HL_TELEGRAM_TABLE_MODE",
        "HL_TESTNET_ACCOUNT_ADDRESS",
        "HL_TESTNET_PRIVATE_KEY",
        "HL_TESTNET_SIGNAL_SOURCE",
        "HL_TESTNET_SUBACCOUNTS_JSON",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
        "TELEGRAM_SIGNAL_BOT_TOKEN",
        "TELEGRAM_SIGNAL_CHAT_ID",
        "TELEGRAM_SIGNAL_THREAD_ID",
        "TELEGRAM_THREAD_ID",
        "UW_API_KEY",
    }
)


def _is_bounded(name: str, value: str) -> bool:
    """A Testnet limit the executor works with, if need be moved into its range (``risk.testnet_limits``)."""
    try:
        bounded_limit(name, value)
    except UnreadableLimitError:
        return False
    return True


def _readable(name: str, value: str) -> bool:
    if name in FLAGS:
        return value.lower() in TRUTHY | FALSY
    if name in CHOICES:
        return value.lower() in CHOICES[name]
    if name in INTEGERS:
        try:
            int(value)
        except ValueError:
            return False
        return True
    if name in TESTNET_LIMIT_BOUNDS:
        return _is_bounded(name, value) and bounded_limit(name, value) == number_or_nan(value)
    return math.isfinite(number_or_nan(value))


def argv_number(name: str, raw: str) -> str:
    """``raw`` as a job argument: the production default when ``name`` is a number ``raw`` does not spell.

    Everything else is ``raw`` as it is: a blank value, a name that is no number here, and every Testnet setting.
    """
    default = INTEGERS.get(name) or NUMBERS.get(name)
    if not default or "TESTNET" in name or not raw.strip() or _readable(name, raw.strip()):
        return raw
    return default


def unreadable_settings() -> list[str]:
    """Names of the settings whose value is not used as written. Unset and blank ones are the default, not a typo."""
    checked = {name: env_str(name) for name in (*FLAGS, *INTEGERS, *NUMBERS, *CHOICES)}
    return sorted(name for name, value in checked.items() if value and not _readable(name, value))


def env_status() -> dict[str, list[str]]:
    """The field of the status file, or nothing when every setting is readable."""
    names = unreadable_settings()
    return {"env_unreadable": names} if names else {}


def _consequence(name: str) -> str:
    if name in TESTNET_LIMIT_BOUNDS and _is_bounded(name, env_str(name)):
        return "outside its range in code, the ceiling or the nearest allowed value applies"
    if name in NUMBERS and name.startswith("HL_TESTNET_"):
        return "the Testnet executor opens nothing until it is fixed, the watchdog keeps reducing positions"
    if name in ("HL_MM_TESTNET_MAX_DD_PCT", "HL_MM_TESTNET_MIN_BOOK_SPREAD_BPS"):
        return "the Testnet market maker does not quote until it is fixed, its leftovers are closed"
    if name in INTEGERS or name in NUMBERS:
        return "the production default applies to job arguments, the default in code elsewhere"
    return "the default in code applies, which may differ from production"


def report_env_status(status: dict[str, list[str]]) -> None:
    """Log the settings of :func:`env_status` once, each with what happens instead, and count them.

    The counter names none of them: it becomes a public metric.
    """
    by_consequence: dict[str, list[str]] = {}
    for name in status.get("env_unreadable", []):
        by_consequence.setdefault(_consequence(name), []).append(name)
        warn_degraded(__name__, "unreadable_setting")
    for consequence, names in by_consequence.items():
        print(f"[hl-worker] cannot read {', '.join(names)}: {consequence}", file=sys.stderr, flush=True)


__all__ = [
    "CHOICES",
    "FLAGS",
    "FREE_TEXT",
    "INTEGERS",
    "NUMBERS",
    "argv_number",
    "env_status",
    "report_env_status",
    "unreadable_settings",
]
