"""Shared Prometheus text-format primitives and render context for the ``hl_quant.metrics`` exporter.

Helpers keep their legacy underscore names so code moved out of the former single-file
``metrics.py`` monolith stays byte-for-byte reviewable; ``hl_quant.metrics`` re-exports them for
backward compatibility. Strictly read-only (JSON/JSONL only, never ``sqlite3``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any

from hl_quant.common.degradation import note_degraded

PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def _escape_label(value: object) -> str:
    s = str(value)
    return s.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _fmt_labels(labels: Mapping[str, object] | None) -> str:
    if not labels:
        return ""
    inner = ",".join(f'{k}="{_escape_label(v)}"' for k, v in labels.items())
    return "{" + inner + "}"


def _fmt_value(value: float) -> str:
    if abs(value) < 5e-7:
        return "0"
    if float(int(value)) == value and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _parse_utc_timestamp(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith(" UTC"):
        text = text[:-4] + "+00:00"
    elif text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _int_opt(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _read_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _percentile_sorted(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, int(math.ceil(pos)))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def _read_optional_jsonl_tail(path: Path, limit: int = 500, *, block_size: int = 65_536) -> list[dict[str, Any]]:
    if limit <= 0 or not path.is_file():
        return []
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            pos = fh.tell()
            if pos <= 0:
                return []
            chunks: list[bytes] = []
            nonempty_seen = 0
            carry = b""
            while pos > 0 and nonempty_seen < limit:
                read_sz = min(block_size, pos)
                pos -= read_sz
                fh.seek(pos, os.SEEK_SET)
                buf = fh.read(read_sz)
                if not buf:
                    break
                parts = (buf + carry).split(b"\n")
                if pos > 0:
                    carry = parts[0]
                    complete = parts[1:]
                else:
                    carry = b""
                    complete = parts
                chunks.append(buf)
                nonempty_seen += sum(1 for ln in complete if ln.strip())
    except OSError:
        return []
    raw_lines = b"".join(reversed(chunks)).splitlines()
    if pos > 0 and raw_lines:
        raw_lines = raw_lines[1:]
    out: list[dict[str, Any]] = []
    for b_line in reversed(raw_lines):
        line = b_line.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError as exc:
            note_degraded(__name__, "jsonl_tail_parse", exc)
            continue
        if isinstance(obj, dict):
            out.append(obj)
            if len(out) >= limit:
                break
    out.reverse()
    return out


def _first_num(doc: dict[str, Any], *keys: str) -> float:
    for k in keys:
        v = _num(doc.get(k))
        if v is not None:
            return v
    return 0.0


def _obs_ms(payload: dict[str, Any] | None) -> float | None:
    if not isinstance(payload, dict):
        return None
    ms = _num(payload.get("observed_at_ms"))
    if ms is not None and ms > 0:
        return ms
    dt = _parse_utc_timestamp(payload.get("observed_at_utc"))
    return dt.timestamp() * 1000.0 if dt is not None else None


# Upper bound of label sets per metric family; the largest family on prod (2026-12-17) had 340.
MAX_SERIES_PER_FAMILY = 1000


def _env_series_cap() -> int:
    raw = os.environ.get("HL_METRICS_MAX_SERIES_PER_FAMILY", "").strip()
    try:
        cap = int(raw) if raw else MAX_SERIES_PER_FAMILY
    except ValueError:
        cap = MAX_SERIES_PER_FAMILY
    return max(1, cap)


class _PromBuilder:
    """Minimal Prometheus text-format builder.

    Samples are grouped per metric family (insertion-ordered) and rendered with a single
    ``# HELP``/``# TYPE`` header followed by all of that family's samples, so families are never
    interleaved even when call sites emit them coin-by-coin in loops. Duplicate label sets within
    a family are dropped (first sample wins) instead of producing an invalid exposition.

    Each family keeps at most ``max_series_per_family`` label sets (``HL_METRICS_MAX_SERIES_PER_FAMILY``,
    default :data:`MAX_SERIES_PER_FAMILY`): a label that grows with the coin or portfolio universe cannot blow
    up the scrape. Series past the cap are dropped and counted in ``hl_metrics_series_dropped_total{family}``,
    which is rendered only when something was dropped.
    """

    def __init__(self, *, max_series_per_family: int | None = None) -> None:
        self._families: dict[str, dict[str, Any]] = {}
        self.duplicates_dropped: int = 0
        self.max_series_per_family = max_series_per_family or _env_series_cap()
        self.series_dropped: dict[str, int] = {}

    def _over_cap(self, name: str, fam: dict[str, Any]) -> bool:
        if len(fam["seen"]) < self.max_series_per_family:
            return False
        self.series_dropped[name] = self.series_dropped.get(name, 0) + 1
        return True

    def emit(
        self,
        name: str,
        value: Any,
        *,
        metric_type: str = "gauge",
        help_text: str = "",
        labels: Mapping[str, object] | None = None,
    ) -> None:
        num = float(value) if isinstance(value, bool) else _num(value)
        if num is None:
            return
        fam = self._families.get(name)
        if fam is None:
            fam = {"help": help_text, "type": metric_type, "samples": [], "seen": set()}
            self._families[name] = fam
        elif help_text and not fam["help"]:
            fam["help"] = help_text
        label_str = _fmt_labels(labels)
        if label_str in fam["seen"]:
            self.duplicates_dropped += 1
            return
        if self._over_cap(name, fam):
            return
        fam["seen"].add(label_str)
        fam["samples"].append(f"{name}{label_str} {_fmt_value(num)}")

    def emit_histogram(
        self,
        name: str,
        values: list[float],
        buckets: tuple[float, ...],
        *,
        help_text: str = "",
        labels: Mapping[str, object] | None = None,
    ) -> None:
        clean_vals = [float(v) for v in values if _num(v) is not None]
        if not clean_vals:
            return
        fam = self._families.get(name)
        if fam is None:
            fam = {"help": help_text, "type": "histogram", "samples": [], "seen": set()}
            self._families[name] = fam
        elif help_text and not fam["help"]:
            fam["help"] = help_text
        base_labels = dict(labels or {})
        base_key = _fmt_labels(base_labels)
        if base_key in fam["seen"]:
            self.duplicates_dropped += 1
            return
        if self._over_cap(name, fam):
            return
        fam["seen"].add(base_key)
        for le in buckets:
            cnt = sum(1 for v in clean_vals if v <= le)
            b_lbl = {**base_labels, "le": _fmt_value(le)}
            fam["samples"].append(f"{name}_bucket{_fmt_labels(b_lbl)} {cnt}")
        inf_lbl = {**base_labels, "le": "+Inf"}
        fam["samples"].append(f"{name}_bucket{_fmt_labels(inf_lbl)} {len(clean_vals)}")
        fam["samples"].append(f"{name}_sum{base_key} {_fmt_value(sum(clean_vals))}")
        fam["samples"].append(f"{name}_count{base_key} {len(clean_vals)}")

    def render(self) -> str:
        lines: list[str] = []
        for name, fam in self._families.items():
            if fam["help"]:
                lines.append(f"# HELP {name} {fam['help']}")
            lines.append(f"# TYPE {name} {fam['type']}")
            lines.extend(fam["samples"])
        if self.series_dropped:
            lines.append("# HELP hl_metrics_series_dropped_total Series dropped by the per-family cardinality cap")
            lines.append("# TYPE hl_metrics_series_dropped_total counter")
            for fam_name, n in sorted(self.series_dropped.items()):
                lines.append(f"hl_metrics_series_dropped_total{_fmt_labels({'family': fam_name})} {n}")
        return ("\n".join(lines) + "\n") if lines else ""


def _nav_guard_active(book: Any) -> bool:
    """True while a book's Bounded NAV Sanity Guard holds its last tick.

    Carry books keep ``nav_guard_triggered`` in ``state.json``, Spot+Perp and the Autopilot in
    ``risk_telemetry``; the XS and Stat-Arb books keep only ``nav_guard_pending_ms`` (dropped once the
    jump is confirmed or gone).
    """
    if not isinstance(book, dict):
        return False
    docs = (book, book.get("risk_telemetry"))
    return any(isinstance(d, dict) and bool(d.get("nav_guard_triggered") or d.get("nav_guard_pending_ms")) for d in docs)


@dataclass
class MetricsContext:
    """Mutable state of one ``render_prometheus_metrics`` call shared by the ordered collector pipeline.

    Inputs are set once. Derived fields mirror the locals of the former single-function exporter:
    each is written by the collector that computes it and read by later collectors, so the
    pipeline order in :data:`hl_quant.telemetry.collectors.PROMETHEUS_PIPELINE` is significant.
    """

    overview: dict[str, Any]
    analytics: dict[str, Any] | None
    diagnostics: dict[str, Any] | None
    data_root: Path | str | None
    now: datetime
    diag: dict[str, Any] = field(init=False, default_factory=dict)
    # 1-2. Worker scheduler & artifact freshness
    ws: Any = None
    testnet_frozen_disabled: bool = False
    job_enabled_map: dict[str, bool] = field(default_factory=dict)
    freshness: Any = None
    # 3. Testnet attribution / audit / risk probe
    attr: Any = None
    testnet_last_ok: bool = True
    testnet_hwm_val: float | None = None
    risk: Any = None
    # 4-9. Paper sleeves, on-chain, Spot+Perp & Autopilot
    hp: Any = None
    hlp_apr_val: float | None = None
    cdp: Any = None
    paper: Any = None
    metamodel_disabled: bool = False
    hlp_tvl_val: float | None = None
    sp: Any = None
    sp_nav_guards: int = 0
    ap_st: Any = None
    ap_nav_guards: int = 0
    fund_weights_pct: dict[str, float] = field(default_factory=dict)
    # 10. Unified strategy leaderboard & desk totals
    lb_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    btc_beta_by_id: dict[str, float] = field(default_factory=dict)
    sp_live_apr: float = 0.0
    sleeve_apr_map: dict[str, float] = field(default_factory=dict)
    boros_live_apr: float = 0.0
    boros_util_pct: float = 0.0
    total_paper_eq: float = 0.0
    total_open_pos: int = 0
    exp_open_pos: int = 0
    mm_sess_doc: Any = None
    total_nav_guards: int = 0
    nav_guard_active: bool = False
    pb_doc: Any = None
    # 13. Extended observability
    ap_attr: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.diag = self.diagnostics if isinstance(self.diagnostics, dict) else {}
