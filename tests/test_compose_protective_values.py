"""``docker-compose.dokploy.yml`` keeps the values that protect the production stack.

Its defaults are what production runs on when nothing is set in Dokploy, and nothing else reads them: a changed
number or a misspelled name there went unnoticed. A deliberate change of a value below is a change of this table too.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ROOT / "docker-compose.dokploy.yml"
_VAR = re.compile(r"\$\{([A-Z0-9_]+):-([^}]*)\}")

# service -> variable -> default. ``""`` is "not set": the code's own default applies (the limits have one in code).
PROTECTIVE: dict[str, dict[str, str]] = {
    "backend": {
        "HL_CORS_ORIGINS": "",
        "HL_METRICS_BEARER_TOKEN": "",
        "HL_REQUIRE_METRICS_AUTH": "false",
        "HL_EXPOSE_ACCOUNT_ADDRESS": "",
        "HL_ENABLE_API_DOCS": "",
        "HL_AUTH_SECRET": "",
        "HL_ADMIN_WALLETS": "",
        "HL_REVOKED_API_TOKEN_JTIS": "",
        "HL_LIVE_FANOUT_RATE_LIMIT_PER_MIN": "",
    },
    "worker": {
        # Orders: off unless switched on, and small when on.
        "HL_ENABLE_TESTNET_EXECUTION": "false",
        "HL_CEX_DEX_CANARY_DRY": "true",
        "HL_TESTNET_MAX_CHILD_USD": "250",
        "HL_TESTNET_MAX_ALT_WEIGHT": "0.08",
        "HL_TESTNET_MAX_CAPITAL_LOSS_PCT": "",
        "HL_TESTNET_MIN_TOP5_DEPTH_USD": "500",
        "HL_TESTNET_MIN_ENTRY_DAY_VOL_USD": "50000000",
        "HL_TESTNET_MIN_ENTRY_OI_USD": "15000000",
        "HL_MM_TESTNET_MAX_DD_PCT": "5",
        # The paper fund: caps, hourly ticks, stops between ticks, one netted XS book.
        "HL_AUTOPILOT_ENFORCE_READINESS_CAPS": "true",
        "HL_AUTOPILOT_HOURLY": "true",
        "HL_LIVE_STOP_WATCH": "true",
        "HL_USE_XS_META_COMBINER": "true",
        "HL_ENABLE_SOFT_PERSISTENCE_ENTRY": "true",
        "HL_STAT_ARB_MAX_LOSS_VOL_MULT": "1.8",
        "HL_SPOT_PERP_HLP_RESERVE_SHARE": "0.0",
        "HL_SPOT_PERP_MAX_HLP_RESERVE_SHARE": "0.05",
        "HL_SPOT_PERP_IDLE_SWEEP_MAX_HLP_SHARE": "0.0",
        "HL_ENABLE_METAMODEL_PAPER": "false",
    },
}


@lru_cache(maxsize=1)
def _names_in_code() -> frozenset[str]:
    """Every ``HL_*`` name in the code, except in the start-up check, which lists the compose names itself."""
    files = [p for d in ("src", "scripts") for p in (ROOT / d).rglob("*") if p.suffix in {".py", ".yaml", ".sh"}]
    files += (ROOT / "config").rglob("*.yaml")
    return frozenset(n for p in files if p.name != "env_check.py" for n in re.findall(r"\bHL_[A-Z0-9_]+\b", p.read_text(encoding="utf-8")))


def compose_problems(text: str) -> list[str]:
    """What is wrong with the environment blocks of a compose file, one line per variable."""
    services: dict[str, Any] = yaml.safe_load(text)["services"]
    out: list[str] = []
    for service, spec in services.items():
        env = {str(k): str(v) for k, v in (spec.get("environment") or {}).items()}
        for name, value in env.items():
            found = _VAR.fullmatch(value)
            if found and found.group(1) != name:
                out.append(f"{service}: {name} takes its value from {found.group(1)}")
            if name.startswith("HL_") and name not in _names_in_code():
                out.append(f"{service}: nothing reads {name}")
        for name, default in PROTECTIVE.get(service, {}).items():
            found = _VAR.fullmatch(env.get(name, ""))
            if found is None:
                out.append(f"{service}: {name} is not ${{{name}:-default}}")
            elif found.group(2) != default:
                out.append(f"{service}: the default of {name} is {found.group(2)!r}, not {default!r}")
    return out


def test_the_production_file_keeps_its_protective_values() -> None:
    assert compose_problems(COMPOSE.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize(
    ("line", "planted"),
    [
        ("${HL_ENABLE_TESTNET_EXECUTION:-false}", "${HL_ENABLE_TESTNET_EXECUTION:-true}"),
        ("${HL_TESTNET_MAX_CHILD_USD:-250}", "${HL_TESTNET_MAX_CHILD_USD:-25000}"),
        ("${HL_TESTNET_MAX_ALT_WEIGHT:-0.08}", "${HL_TESTNET_MAX_ALT_WEIGHT:-0.8}"),
        ("${HL_MM_TESTNET_MAX_DD_PCT:-5}", "${HL_MM_TESTNET_MAX_DD_PCT:-500}"),
        ("HL_TESTNET_MAX_CAPITAL_LOSS_PCT: ", "HL_TESTNET_MAX_CAPITAL_LOS_PCT: "),
        ("${HL_TESTNET_MAX_CAPITAL_LOSS_PCT:-}", "${HL_TESTNET_MAX_CAPITAL_LOS_PCT:-}"),
        ("HL_REQUIRE_METRICS_AUTH: ", "HL_REQUIRE_METRIC_AUTH: "),
        ("${HL_REQUIRE_METRICS_AUTH:-false}", "${HL_REQUIRE_METRICS_AUTH:-flase}"),
        ("${HL_USE_XS_META_COMBINER:-true}", "${HL_USE_XS_META_COMBINER:-false}"),
        ("${HL_AUTOPILOT_HOURLY:-true}", "${HL_AUTOPILOT_HOURLY:-ture}"),
        ("${HL_ENABLE_SOFT_PERSISTENCE_ENTRY:-true}", "${HL_ENABLE_SOFT_PERSISTENCE_ENTRY:-false}"),
        ("${HL_LIVE_STOP_WATCH:-true}", "true"),
    ],
)
def test_a_planted_mistake_is_found(line: str, planted: str) -> None:
    text = COMPOSE.read_text(encoding="utf-8")
    assert text.count(line) == 1
    assert compose_problems(text.replace(line, planted))
