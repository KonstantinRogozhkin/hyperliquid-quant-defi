"""Global Emergency Circuit Breaker (``circuit_breaker.json``) across all desk workers.

Modeled on Neutral Trade's Vault Protections: evaluates risk-probe drawdown/oracle-dev,
H6 on-chain stress, and Autopilot NAV Guard anomalies into a single atomic state file
checked before opening new positions in both Autopilot and Testnet ALO Executor.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import time
from typing import Any

from hl_quant.common.io import read_json_safe as _read_json, write_json_atomic as _write_json_atomic
from hl_quant.common.num import as_float as _f
from hl_quant.common.state_io import exclusive_directory, read_state
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.log_safety import safe_exc_summary
from hl_quant.risk.violations import merge_halt_reasons, parse_drawdown_pct_or_halt

_logger = logging.getLogger(__name__)


# The breaker is evaluated every 7-8 minutes. A file older than this says nothing about the present, so it stops
# entries instead of vouching for them.
MAX_EVALUATION_AGE_MS = 45 * 60_000


def _read_latch(path: Path) -> dict[str, Any] | None:
    state = read_state(path)
    if state is None:
        return None
    tripped = state.get("tripped")
    manual = state.get("manual_ack_required", False)
    if (
        not isinstance(tripped, bool)
        or not isinstance(manual, bool)
        or (not tripped and (manual or state.get("severity", "ok") != "ok"))
        or not isinstance(state.get("reasons", []), list)
    ):
        raise ValueError("Inconsistent circuit breaker state")
    return state


@dataclass(frozen=True, slots=True)
class CircuitBreakerConfig:
    max_mark_oracle_dev_pct: float = 5.0
    degraded_cooldown_minutes: int = 60
    halt_on_h6_critical: bool = True
    halt_on_autopilot_nav_guard: bool = True
    halt_on_reconciliation_drift: bool = True
    h6_systemic_coins: tuple[str, ...] = ("BTC", "ETH", "SOL", "HYPE")
    h6_min_alt_alerts_for_contagion: int = 3
    h6_systemic_min_day_vol_usd: float = 100_000_000.0

    def config_hash(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]


def evaluate_global_circuit_breaker(
    data_root: Path,
    *,
    cfg: CircuitBreakerConfig = CircuitBreakerConfig(),
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Evaluate desk-wide risk signals and persist atomic ``data_root / circuit_breaker.json``."""
    with exclusive_directory(data_root):
        return _evaluate_locked(data_root, cfg, now_ms)


def _evaluate_locked(data_root: Path, cfg: CircuitBreakerConfig, now_ms: int | None) -> dict[str, Any]:
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    obs_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    cb_path = data_root / "circuit_breaker.json"
    prev = _read_latch(cb_path) or {}

    reasons: list[dict[str, str]] = []
    severity = "ok"
    manual_ack_required = False

    # 1. Testnet Risk Probe
    risk = _read_json(data_root / "hl_testnet_risk" / "latest.json")
    if isinstance(risk, dict):
        dd_pct, dd_err = parse_drawdown_pct_or_halt(risk.get("drawdown_pct"))
        if dd_err is not None:
            severity, manual_ack_required = "halted", True
            reasons.append(dd_err)
        ks_pct = _f(risk.get("kill_switch_drawdown_pct"), 10.0)
        if ks_pct > 0.0 and dd_pct >= ks_pct:
            severity = "halted"
            manual_ack_required = True
            reasons.append({"source": "testnet_risk", "code": "drawdown_kill_switch", "detail": f"dd={dd_pct:.2f}% >= {ks_pct:.2f}%"})
        cap_headroom = risk.get("capital_floor_headroom_pct")
        if cap_headroom is not None and _f(cap_headroom) <= 0.0:
            severity = "halted"
            manual_ack_required = True
            reasons.append({"source": "testnet_risk", "code": "capital_floor_breach", "detail": f"headroom={_f(cap_headroom):.2f}%"})
        dev_pct = _f(risk.get("max_mark_oracle_dev_pct"))
        if abs(dev_pct) >= cfg.max_mark_oracle_dev_pct:
            if severity == "ok":
                severity = "degraded"
            reasons.append({"source": "testnet_risk", "code": "mark_oracle_divergence", "detail": f"dev={dev_pct:+.2f}%"})

    # 2. On-Chain H6 Stress Regime (systemic majors/high-vol or >=3 simultaneous alt alerts)
    if cfg.halt_on_h6_critical:
        oc = _read_json(data_root / "hl_onchain_events" / "latest_snapshot.json")
        if isinstance(oc, dict):
            h6_events = oc.get("h6_events")
            systemic_hits: list[dict[str, Any]] = []
            all_critical_hits: list[dict[str, Any]] = []
            systemic_set = {c.upper() for c in cfg.h6_systemic_coins}
            if isinstance(h6_events, list):
                for ev in h6_events:
                    if not isinstance(ev, dict):
                        continue
                    st_type = str(ev.get("stress_type") or "").upper()
                    if bool(ev.get("alert")) and st_type in ("CRASH_BOOK_STRESS", "ORACLE_DECOUPLING"):
                        all_critical_hits.append(ev)
                        coin_u = str(ev.get("coin") or "").upper()
                        day_vol = _f(ev.get("day_vol_usd"), 0.0)
                        if coin_u in systemic_set or day_vol >= cfg.h6_systemic_min_day_vol_usd:
                            systemic_hits.append(ev)
            trigger_hits = (
                systemic_hits
                if systemic_hits
                else (all_critical_hits if len(all_critical_hits) >= cfg.h6_min_alt_alerts_for_contagion else [])
            )
            if trigger_hits:
                critical_ev = str(trigger_hits[0].get("stress_type") or "").upper()
                hit_coins = [str(ev.get("coin") or "").upper() for ev in trigger_hits if ev.get("coin")]
                if severity == "ok":
                    severity = "degraded"
                reasons.append(
                    {
                        "source": "onchain_events",
                        "code": "h6_critical_stress",
                        "detail": f"coins={','.join(hit_coins[:4])} stress_type={critical_ev}" if hit_coins else f"stress_type={critical_ev}",
                    }
                )
            else:
                h6 = oc.get("h6_regime") or oc.get("funding_regime") or {}
                regime = str(
                    (h6.get("regime") if isinstance(h6, dict) else None)
                    or oc.get("h6_stress_regime")
                    or ""
                ).upper()
                if regime in ("CRITICAL", "EXTREME_STRESS", "HALT"):
                    if severity == "ok":
                        severity = "degraded"
                    reasons.append(
                        {"source": "onchain_events", "code": "h6_critical_stress", "detail": f"regime={regime}"}
                    )

    # 3. Autopilot NAV Guard
    if cfg.halt_on_autopilot_nav_guard:
        ap_st = _read_json(portfolio_store(data_root).state)
        if isinstance(ap_st, dict) and isinstance(ap_st.get("risk_telemetry"), dict):
            if bool(ap_st["risk_telemetry"].get("nav_guard_triggered")):
                if severity == "ok":
                    severity = "degraded"
                reasons.append({"source": "autopilot", "code": "nav_guard_triggered", "detail": str(ap_st["risk_telemetry"].get("nav_guard_reason") or "NAV guard")})

    # 4. Exchange Reconciliation Drift
    if cfg.halt_on_reconciliation_drift:
        rec = _read_json(data_root / "hl_reconciliation" / "latest.json")
        if isinstance(rec, dict) and rec.get("ok") is False:
            if severity == "ok":
                severity = "degraded"
            breaches = ", ".join(str(b) for b in (rec.get("breaches") or [])[:3])
            reasons.append({"source": "reconciliation", "code": "reconciliation_drift", "detail": breaches or "ledger drift"})

    # Latch manual-ack halts until explicitly cleared; preserve prior halt reasons when concurrent events appear
    if prev.get("tripped") and (prev.get("manual_ack_required") or prev.get("severity") in ("halted", "halt")) and severity != "halted":
        severity = "halted"
        manual_ack_required = True
        reasons = merge_halt_reasons(prev.get("reasons"), reasons)

    tripped = severity in ("degraded", "halted")
    cooldown_ms = int(cfg.degraded_cooldown_minutes * 60_000)
    same_cfg = prev.get("config_hash") == cfg.config_hash()
    raw_reasons = prev.get("reasons")
    prev_reasons = raw_reasons if isinstance(raw_reasons, list) else []
    only_recon_prev = bool(prev_reasons) and all(
        isinstance(r, dict) and r.get("code") == "reconciliation_drift" for r in prev_reasons
    )
    if not same_cfg:
        prev_mkt_cd = 0
        prev_mkt_reasons: list[dict[str, str]] = []
    elif "market_cooldown_until_ms" in prev:
        prev_mkt_cd = int(prev.get("market_cooldown_until_ms") or 0)
        raw_mr = prev.get("market_cooldown_reasons")
        prev_mkt_reasons = list(raw_mr) if isinstance(raw_mr, list) else []
    else:
        prev_mkt_cd = 0 if only_recon_prev else int(prev.get("cooldown_until_ms") or 0)
        prev_mkt_reasons = [
            r for r in prev_reasons if isinstance(r, dict) and r.get("code") != "reconciliation_drift"
        ]

    mkt_stress_reasons = [r for r in reasons if r.get("code") != "reconciliation_drift"]
    if severity == "degraded" and mkt_stress_reasons:
        market_cooldown_until = max(prev_mkt_cd, ts_ms + cooldown_ms)
        market_cooldown_reasons = mkt_stress_reasons
    elif prev_mkt_cd > ts_ms:
        market_cooldown_until = prev_mkt_cd
        market_cooldown_reasons = prev_mkt_reasons
    else:
        market_cooldown_until = 0
        market_cooldown_reasons = []

    if tripped:
        tripped_at = int(prev.get("tripped_at_ms") or ts_ms) if prev.get("tripped") else ts_ms
        cooldown_until = market_cooldown_until if severity == "degraded" else 0
    else:
        if prev.get("tripped") and prev.get("severity") == "degraded" and market_cooldown_until > ts_ms:
            tripped = True
            severity = "degraded"
            tripped_at = int(prev.get("tripped_at_ms") or ts_ms)
            cooldown_until = market_cooldown_until
            reasons = list(
                market_cooldown_reasons
                or [{"source": "circuit_breaker", "code": "cooldown_active", "detail": "awaiting cooldown"}]
            )
        else:
            tripped_at = 0
            cooldown_until = 0

    payload = {
        "tripped": tripped,
        "severity": severity,
        "manual_ack_required": manual_ack_required,
        "reasons": reasons,
        "tripped_at_ms": tripped_at,
        "cooldown_until_ms": cooldown_until,
        "market_cooldown_until_ms": market_cooldown_until,
        "market_cooldown_reasons": market_cooldown_reasons,
        "evaluated_at_ms": ts_ms,
        "evaluated_at_utc": obs_utc,
        "config_hash": cfg.config_hash(),
    }
    _write_json_atomic(cb_path, payload)
    return payload


def evaluate_before_testnet(data_root: Path) -> None:
    """Evaluate the breaker ahead of a Testnet read, so an outage there cannot freeze the other signals.

    H6 stress and the Autopilot NAV guard do not depend on Testnet. A corrupt latch keeps entries halted by
    itself and must not stop the caller's own monitoring, so it is only logged here; the evaluation after the
    read still raises.
    """
    try:
        evaluate_global_circuit_breaker(data_root)
    except (OSError, ValueError, RecursionError) as exc:
        _logger.warning("circuit_breaker_evaluation_failed: %s", safe_exc_summary(exc))


def is_entries_halted(data_root: Path | None, *, now_ms: int | None = None) -> tuple[bool, str]:
    """Fast read-only check whether new risk-increasing entries are halted.

    Only ``evaluate_global_circuit_breaker`` (after observing clean underlying signals AND
    ``ts_ms >= cooldown_until_ms``) or ``clear_circuit_breaker`` clears a tripped latch. An evaluation older
    than ``MAX_EVALUATION_AGE_MS`` at ``now_ms`` halts entries too.
    """
    if data_root is None:
        return False, ""
    cb_path = data_root / "circuit_breaker.json"
    try:
        cb = _read_latch(cb_path)
    except (OSError, ValueError, RecursionError):
        return True, "corrupt_circuit_breaker_state"
    if cb is None:
        return False, ""
    if not cb["tripped"]:
        ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        if ts_ms - _f(cb.get("evaluated_at_ms")) > MAX_EVALUATION_AGE_MS:
            return True, "stale_circuit_breaker_evaluation"
        return False, ""
    reasons = cb.get("reasons") or []
    codes = ",".join(str(r.get("code") or "tripped") for r in reasons if isinstance(r, dict)) or str(cb.get("severity") or "halted")
    return True, codes


def clear_circuit_breaker(
    data_root: Path,
    *,
    reason: str = "manual_ack",
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Explicitly acknowledge and clear a latched circuit breaker."""
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    obs_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    cb_path = data_root / "circuit_breaker.json"
    payload = {
        "tripped": False,
        "severity": "ok",
        "manual_ack_required": False,
        "reasons": [],
        "cleared_reason": reason,
        "tripped_at_ms": 0,
        "cooldown_until_ms": 0,
        "evaluated_at_ms": ts_ms,
        "evaluated_at_utc": obs_utc,
        "config_hash": CircuitBreakerConfig().config_hash(),
    }
    with exclusive_directory(data_root):
        _write_json_atomic(cb_path, payload)
    return payload
