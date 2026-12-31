"""What the live fund has and hand-made test funds miss: its allocator config and the legs its books write.

``live_fund_config`` is resolved by the command the scheduler runs.

A tick test under ``primary_policy`` that builds its own ``AutopilotConfig(...)`` runs the live policy on a
config the fund never has: 97 of its 204 fields differ from the defaults (2026-12-30). Take this one and
``dataclasses.replace`` only what the test is about.
"""

from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path
import tempfile
from typing import Any
from unittest import mock

from typer.testing import CliRunner

from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.hl_autopilot_scenarios import config_from_dict
from hl_quant.scheduler import build_job_specs
from scripts.analytics import run_hl_autopilot_tick as tick_cli

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def live_fund_config() -> AutopilotConfig:
    """``config/strategies/autopilot.yaml`` through the ``autopilot_allocator`` job and its CLI, without a tick."""
    # A developer's own HL_* overrides must not reach the tests.
    clean = {k: v for k, v in os.environ.items() if not k.startswith("HL_") or k == "HL_DISABLE_DOTENV"}
    with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, clean, clear=True):
        job = next(j for j in build_job_specs() if j.name == "autopilot_allocator")
        _python, script, *flags = job.build_command(ROOT, Path(tmp), False)
        assert Path(script) == ROOT / "scripts/analytics/run_hl_autopilot_tick.py"
        out = Path(tmp) / "cfg.json"
        result = CliRunner().invoke(tick_cli.app, [*flags, "--dump-config-json", str(out)], catch_exceptions=False)
        assert result.exit_code == 0, result.output
        return config_from_dict(json.loads(out.read_text(encoding="utf-8")))


def xs_leg(coin: str, notional_usd: float, *, px: float = 100.0) -> dict[str, Any]:
    """One position of an XS book as ``apps.xsec.fills`` writes it. Without ``qty`` and ``last_mark_px`` the fund never
    revalues the leg, so a test cannot see a wrong sign or a stale price."""
    return {
        "coin": coin, "side": "long" if notional_usd > 0 else "short", "qty": notional_usd / px, "last_mark_px": px,
        "opened_ms": 1, "notional_usd": abs(notional_usd), "signed_notional_usd": notional_usd,
    }  # fmt: skip
