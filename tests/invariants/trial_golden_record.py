"""Record the forward-trial golden: the trial summary of a synthetic history and what the readers serve from it.

Run once, on the code that still has ``record_trial``::

    .venv/bin/python -m tests.invariants.trial_golden_record

It writes ``tests/fixtures/forward_trial_golden/summary.json`` (the legacy ``forward_trial/summary.json``) and
``golden.json`` (``trial_scoreboard`` of it, ``/overview.autopilot_trial`` and ``/portfolios.trial``).
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

from fastapi.testclient import TestClient

from hl_quant.api.app import create_app
from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.trial import paired_comparison, record_trial, score_trial
from hl_quant.autopilot.trial_view import trial_scoreboard
from hl_quant.common.io import read_json_safe, write_json_atomic
from tests.invariants.trial_golden import (
    FIXTURE_DIR,
    TICKS,
    market,
    paired_profiles,
    score_inputs,
    tick_ms,
    write_children,
)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for i in range(TICKS):
            write_children(root, i)
            record_trial(root, root / "hl_autopilot", AutopilotConfig(), market(i), tick_ms(i))
        summary = read_json_safe(root / "hl_autopilot/forward_trial/summary.json")
        assert summary["status"] == "collecting" and summary["paired"]["aligned"], summary["status"]
        assert summary["paired"]["days"] >= 3, summary["paired"]
        FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
        # Only what the readers and the scoring use; build- and machine-specific receipts are dropped.
        for key in ("receipt", "environment", "environment_hash", "environment_revisions"):
            summary.pop(key, None)
        write_json_atomic(FIXTURE_DIR / "summary.json", summary)
        api_root = root / "api"
        write_json_atomic(api_root / "hl_autopilot/forward_trial/summary.json", summary)
        client = TestClient(create_app(data_root=api_root, warmup=False))
        golden = {
            "scoreboard": trial_scoreboard(summary),
            "overview_autopilot_trial": client.get("/api/v1/overview").json()["autopilot_trial"],
            "portfolios_trial": client.get("/api/v1/portfolios").json()["trial"],
            # The bootstrap statistics on 40 completed days (the history above is too short for them).
            "score": [score_trial(excess, **kwargs) for excess, kwargs in score_inputs()],
            "paired": paired_comparison(paired_profiles()),
        }
        (FIXTURE_DIR / "golden.json").write_text(json.dumps(golden, indent=1, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
