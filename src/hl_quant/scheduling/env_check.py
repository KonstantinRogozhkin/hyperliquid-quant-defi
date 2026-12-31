"""Settings of the worker that hold a value nobody can read.

A flag or a number that cannot be parsed falls back to the default in code. For several flags that is the opposite
of the production value (``docker-compose.dokploy.yml``), so a typo changes the schedule or switches a watch off
without a word. The worker checks its settings once, when it starts: it names the bad ones in the log and in its
status file (``env_unreadable``) and counts them as degradations. It starts anyway, because a typo in the digest
must not stop the fund.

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
INTEGERS: frozenset[str] = frozenset(
    {
        "HL_CROWDCENT_SLOT",
        "HL_FINZDATA_MAX_TICKERS",
        "HL_LIQ_TOP_FUNDING_COINS",
        "HL_LIQ_TOP_WHALES",
        "HL_PAPER_MAX_COINS",
        "HL_SETTLEMENT_MAX_COINS",
        "HL_UW_MAX_TICKERS",
    }
)
NUMBERS: frozenset[str] = frozenset(
    {
        "HL_BACKUP_MAX_TOTAL_GB",
        "HL_BACKUP_MIN_FREE_GB",
        "HL_DIGEST_ALLORA_WINDOW_HOURS",
        "HL_MM_CALIBRATION_SEC",
        "HL_MM_TESTNET_MAX_DD_PCT",
        "HL_MM_TESTNET_MIN_BOOK_SPREAD_BPS",
        "HL_MM_TESTNET_SESSION_SEC",
        "HL_ORDER_LEDGER_MAX_MB",
        "HL_SPOT_PERP_HLP_RESERVE_SHARE",
        "HL_SPOT_PERP_IDLE_SWEEP_MAX_HLP_SHARE",
        "HL_SPOT_PERP_MAX_HLP_RESERVE_SHARE",
        "HL_STAT_ARB_MAX_LOSS_VOL_MULT",
        "HL_TELEGRAM_AI_TIMEOUT_S",
        "HL_TESTNET_MAX_ALT_WEIGHT",
        "HL_TESTNET_MAX_CAPITAL_LOSS_PCT",
        "HL_TESTNET_MAX_CHILD_USD",
        "HL_TESTNET_MIN_ENTRY_DAY_VOL_USD",
        "HL_TESTNET_MIN_ENTRY_OI_USD",
        "HL_TESTNET_MIN_TOP5_DEPTH_USD",
        "HL_WORKER_STARTUP_CATCHUP_MIN",
    }
)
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
        try:
            return bounded_limit(name, value) == number_or_nan(value)  # above its ceiling: not used as written
        except UnreadableLimitError:
            return False
    return math.isfinite(number_or_nan(value))


def unreadable_settings() -> list[str]:
    """Names of the settings whose value is not used as written. Unset and blank ones are the default, not a typo."""
    checked = {name: env_str(name) for name in (*FLAGS, *INTEGERS, *NUMBERS, *CHOICES)}
    return sorted(name for name, value in checked.items() if value and not _readable(name, value))


def env_status() -> dict[str, list[str]]:
    """The field of the status file, or nothing when every setting is readable."""
    names = unreadable_settings()
    return {"env_unreadable": names} if names else {}


def report_env_status(status: dict[str, list[str]]) -> None:
    """Log the settings of :func:`env_status` once and count each as a degradation of this process."""
    names = status.get("env_unreadable")
    if not names:
        return
    print(
        f"[hl-worker] settings that cannot be read, a value from the code is used instead: {', '.join(names)}",
        file=sys.stderr,
        flush=True,
    )
    for name in names:
        warn_degraded(__name__, name)


__all__ = ["CHOICES", "FLAGS", "FREE_TEXT", "INTEGERS", "NUMBERS", "env_status", "report_env_status", "unreadable_settings"]
