"""Gate counters of the Testnet executor, rebuilt from its audit log and attribution."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from hl_quant.common.degradation import note_degraded
from hl_quant.common.io import dict_or_empty
from hl_quant.diagnostics.telemetry._shared import _f, _opt_f, _read_json


@dataclass
class _AuditTally:
    """Rejections and fills of the audit records inside the window."""

    rejections: dict[str, int] = field(default_factory=dict)
    recent: list[dict[str, Any]] = field(default_factory=list)
    breakdown: dict[str, dict[str, int]] = field(default_factory=dict)
    fills: int = 0
    has_fill_evidence: bool = False


def _json_or_none(raw_line: str) -> Any:
    try:
        return json.loads(raw_line)
    except Exception as exc:
        note_degraded(__name__, "audit_line", exc)
        return None


def _audit_record_gates(rec: dict[str, Any]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """``(gates, raw reasons)`` per coin blocked in one executor cycle."""
    per_coin_gates: dict[str, list[str]] = {}
    per_coin_raw: dict[str, list[str]] = {}

    def _add_coin_gate(c_name: str, gate: str, raw_r: str) -> None:
        gs = per_coin_gates.setdefault(c_name, [])
        if gate not in gs:
            gs.append(gate)
        rs = per_coin_raw.setdefault(c_name, [])
        if raw_r not in rs:
            rs.append(raw_r)

    l2_liq = dict_or_empty(rec.get("l2_liquidity_rejections"))
    for l2_coin, l2_reasons in l2_liq.items():
        coin_s = str(l2_coin or "").strip()
        if not coin_s:
            continue
        r_list = [str(x).lower() for x in (l2_reasons if isinstance(l2_reasons, list) else [l2_reasons]) if x]
        raw_str = ",".join(r_list) or "l2_liquidity_rejections"
        added_l2 = False
        for r_item in r_list:
            if "spread" in r_item:
                _add_coin_gate(coin_s, "spread_gate", raw_str)
            else:
                _add_coin_gate(coin_s, "l2_slippage", raw_str)
            added_l2 = True
        if not added_l2:
            _add_coin_gate(coin_s, "l2_slippage", raw_str)
    thin_coins = rec.get("thin_book_blocked_coins")
    if isinstance(thin_coins, list):
        for cb in thin_coins:
            coin_s = str(cb or "").strip()
            if coin_s and coin_s not in l2_liq:
                _add_coin_gate(coin_s, "l2_slippage", "thin_book_blocked_coins")
    block_groups = (
        ("oracle_band_blocked_coins", "book_mark_div"),
        ("allowlist_blocked_coins", "liquidity_gate"),
        ("toxic_asset_blocked_coins", "other"),
    )
    for fld, canon_r in block_groups:
        coins_b = rec.get(fld)
        if not isinstance(coins_b, list):
            continue
        for cb in coins_b:
            coin_s = str(cb or "").strip()
            if coin_s:
                _add_coin_gate(coin_s, canon_r, fld)
    return per_coin_gates, per_coin_raw


def _tally_audit(
    audit_path: Path, *, tn_cut_ms: int, tn_upper_ms: int, tn_obs_ms: int, count_fills: bool
) -> _AuditTally:
    from hl_quant.analytics._shared import is_dry_run_audit_rec

    tally = _AuditTally()
    tn_rej, tn_recent_rej, tn_gate_breakdown = tally.rejections, tally.recent, tally.breakdown
    try:
        raw_lines = audit_path.read_text(encoding="utf-8").splitlines()
    except Exception as exc:
        note_degraded(__name__, "audit_log", exc)
        raw_lines = []
    for raw_line in raw_lines:
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        rec = _json_or_none(raw_line)
        if not isinstance(rec, dict) or is_dry_run_audit_rec(rec):
            continue
        r_ts = int(_f(rec.get("ts_ms") or rec.get("observed_at_ms"), 0.0))
        if tn_cut_ms > 0 and r_ts > 0 and r_ts < tn_cut_ms:
            continue
        if tn_upper_ms > 0 and r_ts > tn_upper_ms:
            continue
        if count_fills:
            fc = _opt_f(rec.get("filled_count"))
            if fc is not None:
                tally.fills += max(0, int(fc))
                tally.has_fill_evidence = True
            elif isinstance(rec.get("fills"), list):
                tally.fills += len(rec["fills"])
                tally.has_fill_evidence = True
        per_coin_gates, per_coin_raw = _audit_record_gates(rec)
        for coin_s, gates_list in per_coin_gates.items():
            primary_gate = gates_list[0]
            tn_rej[primary_gate] = tn_rej.get(primary_gate, 0) + 1
            is_sole_g = len(gates_list) == 1
            for fg in gates_list:
                dst_gb = tn_gate_breakdown.setdefault(fg, {"failed_total": 0, "sole_blocker_count": 0})
                dst_gb["failed_total"] += 1
                if is_sole_g:
                    dst_gb["sole_blocker_count"] += 1
                else:
                    for og in gates_list:
                        if og != fg:
                            co_k = f"co_failed_with_{og}"
                            dst_gb[co_k] = int(dst_gb.get(co_k, 0)) + 1
            tn_recent_rej.append(
                {
                    "ts_ms": r_ts or tn_obs_ms,
                    "symbol": coin_s,
                    "reason": primary_gate,
                    "reason_raw": ",".join(per_coin_raw.get(coin_s, [])),
                    "failed_gates": gates_list,
                }
            )
    return tally


def testnet_source(
    data_root: Path, *, norm_window: str, abs_cutoff_ms: int, window_ms: int, latest_ts_ms: int
) -> dict[str, Any] | None:
    """State-like document of ``testnet_executor``; ``None`` when it has neither a risk probe nor an attribution."""
    tn_risk = _read_json(data_root / "hl_testnet_risk" / "latest.json") or {}
    tn_attr = _read_json(data_root / "hl_testnet_attribution" / "attribution.json") or {}
    if not (tn_risk or tn_attr):
        return None
    tn_attr_obs_ms = int(_f(tn_attr.get("observed_at_ms"), 0.0))
    tn_obs_ms = int(_f(tn_risk.get("observed_at_ms") or tn_attr_obs_ms or latest_ts_ms, 0.0))
    tn_rej: dict[str, int] = {}
    tn_recent_rej: list[dict[str, Any]] = []
    tn_gate_breakdown: dict[str, dict[str, int]] = {}
    if norm_window in {"24h", "7d", "since_deploy"}:
        tn_wins = (
            tn_attr["windowed_attribution"]
            if isinstance(tn_attr.get("windowed_attribution"), dict)
            else dict_or_empty(tn_attr.get("windows"))
        )
        tn_win = (
            tn_wins.get(norm_window)
            if (norm_window in {"24h", "7d"} and isinstance(tn_wins.get(norm_window), dict))
            else None
        )
        if norm_window == "since_deploy":
            tn_cut_ms = abs_cutoff_ms
            tn_upper_ms = 0
        else:
            # Anchor rolling audit window to tn_attr.observed_at_ms when windowed_attribution is present
            # so fills and rejections cover the exact same [tn_upper_ms - window_ms, tn_upper_ms] interval.
            tn_upper_ms = tn_attr_obs_ms if (tn_win is not None and tn_attr_obs_ms > 0) else 0
            anchor_ms = tn_upper_ms if tn_upper_ms > 0 else tn_obs_ms
            tn_cut_ms = (anchor_ms - window_ms) if anchor_ms > 0 else abs_cutoff_ms
        if tn_win is not None:
            passed_tn: float | None = _opt_f(tn_win.get("fills_count"))
            if passed_tn is None:
                passed_tn = 0.0
        elif norm_window == "since_deploy" and abs_cutoff_ms > 0:
            passed_tn = None
        else:
            passed_tn = _opt_f(tn_attr.get("total_fills"))
            if passed_tn is None:
                passed_tn = _opt_f(tn_attr.get("fills_count"))
        audit_path = data_root / "hl_testnet_audit.jsonl"
        if audit_path.is_file():
            count_fills = norm_window == "since_deploy" and abs_cutoff_ms > 0
            tally = _tally_audit(
                audit_path, tn_cut_ms=tn_cut_ms, tn_upper_ms=tn_upper_ms, tn_obs_ms=tn_obs_ms, count_fills=count_fills
            )
            tn_rej, tn_recent_rej, tn_gate_breakdown = tally.rejections, tally.recent, tally.breakdown
            if count_fills and tally.has_fill_evidence:
                passed_tn = float(tally.fills)
        if (
            not tn_rej
            and isinstance(tn_attr.get("gate_rejections"), dict)
            and norm_window == "since_deploy"
            and abs_cutoff_ms <= 0
        ):
            tn_rej = dict(tn_attr["gate_rejections"])
    else:
        if isinstance(tn_attr.get("gate_rejections"), dict):
            tn_rej = dict(tn_attr["gate_rejections"])
        elif int(_f(tn_attr.get("alo_rejected_cross"))) > 0:
            tn_rej["spread_gate"] = int(_f(tn_attr.get("alo_rejected_cross")))
        passed_tn = _opt_f(tn_attr.get("total_fills"))
        if passed_tn is None:
            passed_tn = _opt_f(tn_attr.get("fills_count"))
        tn_recent_rej = list(tn_attr.get("recent_gate_rejections") or [])
    return {
        "last_tick_ms": tn_risk.get("observed_at_ms") or tn_attr.get("observed_at_ms"),
        "gate_rejections": tn_rej,
        **({"gate_breakdown": tn_gate_breakdown} if tn_gate_breakdown else {}),
        **({"signals_passed_count": int(passed_tn)} if passed_tn is not None else {}),
        "recent_gate_rejections": tn_recent_rej[-100:],
    }
