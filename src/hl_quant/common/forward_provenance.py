"""What was frozen, on which data and when: the record behind an auditable forward-hold verdict."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ForwardProvenance:
    """Cryptographic and temporal provenance required for auditable forward-hold verdicts."""

    code_sha256: str
    data_sha256: str
    config_sha256: str
    submitted_at_ms: int
    build_sha: str = ""
    # Selection context at the freeze, from ``trial_ledger.py summary --json``: checks run in the session, and the
    # candidate's DSR and FDR q-value against the whole journal. Informational, the verdict does not depend on them.
    session_n_trials: int | None = None
    dsr: float | None = None
    bh_q_value: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
