"""Gate counters of every sleeve, read once before the cutoff of the report is known."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hl_quant.common.io import dict_or_empty
from hl_quant.diagnostics.telemetry._shared import _STRATEGY_FOLDERS, _f, _read_json, normalize_gate_reason
from hl_quant.diagnostics.telemetry.gate_report.testnet_source import testnet_source
from hl_quant.diagnostics.telemetry.gate_rules import _extract_boros_gate_state
from hl_quant.domain.mm_universe import quoted_mm_universe

# ``(strategy key, state-like document, whether it is a snapshot without a history of its own)``
GateSource = tuple[str, dict[str, Any] | None, bool]


def hour_index(key: Any) -> int | None:
    """Hour number of a ``gate_hourly_buckets`` key, ``None`` for a foreign key."""
    try:
        return int(key)
    except (TypeError, ValueError):
        return None


class TsBounds:
    """Newest and oldest event time over all sources."""

    def __init__(self) -> None:
        self.latest_ts_ms = 0
        self.earliest_ts_ms = 0

    def note(self, ts_val: int) -> None:
        if ts_val <= 1_000_000_000_000:
            return
        if ts_val > self.latest_ts_ms:
            self.latest_ts_ms = ts_val
        if self.earliest_ts_ms == 0 or ts_val < self.earliest_ts_ms:
            self.earliest_ts_ms = ts_val

    def scan(self, st: dict[str, Any] | None) -> None:
        if not isinstance(st, dict):
            return
        ts = int(_f(st.get("last_tick_ms") or st.get("observed_at_ms")))
        self.note(ts)
        st_start = int(_f(st.get("started_at_ms") or st.get("gate_hourly_buckets_since_ms")))
        self.note(st_start)
        raw_b = st.get("gate_hourly_buckets")
        if isinstance(raw_b, dict):
            for hk in raw_b:
                h_idx = hour_index(hk)
                if h_idx is None:
                    continue
                self.note(h_idx * 3_600_000)
        for key in ("recent_gate_rejections", "recent_gate_passes"):
            raw_ev = st.get(key)
            if isinstance(raw_ev, list):
                for ev in raw_ev:
                    if isinstance(ev, dict):
                        ev_ts = int(_f(ev.get("ts_ms")))
                        self.note(ev_ts)


def _mm_source(data_root: Path) -> dict[str, Any] | None:
    """Pauses of the market maker, scoped to the active universe and open-inventory coins so retired coins never leak in."""
    mm_doc = _read_json(data_root / "hl_mm_paper_queue" / "summary.json") or {}
    if not mm_doc:
        return None
    summaries = dict_or_empty(mm_doc.get("summaries"))
    mm_active_univ = quoted_mm_universe(mm_doc)
    mm_rej: dict[str, int] = {}
    active_mm = 0
    for coin_k, csum in summaries.items():
        if not isinstance(csum, dict):
            continue
        c_name = str(csum.get("coin") or coin_k)
        inv_abs = abs(_f(csum.get("inventory_usd"), 0.0))
        if mm_active_univ is not None and c_name not in mm_active_univ and inv_abs <= 1e-6:
            continue
        pr = str(csum.get("halt_reason") or csum.get("pause_reason") or "").strip()
        is_paused = bool(csum.get("paused") or pr)
        if is_paused:
            r_key = normalize_gate_reason(pr.split(":", 1)[0].strip() if pr else "paused")
            mm_rej[r_key] = mm_rej.get(r_key, 0) + 1
        else:
            active_mm += 1
    raw_mm_recent = [e for e in (mm_doc.get("recent_gate_rejections") or []) if isinstance(e, dict)]
    if mm_active_univ is not None:
        raw_mm_recent = [
            e for e in raw_mm_recent if str(e.get("symbol") or e.get("coin") or "").strip() in mm_active_univ
        ]
    mm_gate_counts = (
        mm_rej if (mm_active_univ is not None or not mm_doc.get("gate_rejections")) else mm_doc.get("gate_rejections")
    )
    return {
        "last_tick_ms": mm_doc.get("observed_at_ms"),
        "gate_rejections": mm_gate_counts,
        "signals_passed_count": active_mm,
        "recent_gate_rejections": raw_mm_recent,
    }


def load_gate_sources(
    data_root: Path, *, norm_window: str, abs_cutoff_ms: int, window_ms: int
) -> tuple[list[GateSource], TsBounds]:
    """All sleeves, then ``mm_paper_queue`` and ``testnet_executor``, with the time span they cover."""
    raw_sources: list[GateSource] = []
    bounds = TsBounds()
    for strat, folder in _STRATEGY_FOLDERS.items():
        st_doc = _read_json(data_root / folder / "state.json")
        is_snap_derived = False
        if strat == "boros_paper":
            st_doc = _extract_boros_gate_state(data_root, st_doc)
            is_snap_derived = bool(isinstance(st_doc, dict) and st_doc.get("_boros_snapshot_derived"))
        bounds.scan(st_doc)
        raw_sources.append((strat, st_doc, is_snap_derived))

    mm_synth = _mm_source(data_root)
    bounds.scan(mm_synth)
    raw_sources.append(("mm_paper_queue", mm_synth, True))

    tn_synth = testnet_source(
        data_root,
        norm_window=norm_window,
        abs_cutoff_ms=abs_cutoff_ms,
        window_ms=window_ms,
        latest_ts_ms=bounds.latest_ts_ms,
    )
    bounds.scan(tn_synth)
    raw_sources.append(("testnet_executor", tn_synth, False))
    return raw_sources, bounds
