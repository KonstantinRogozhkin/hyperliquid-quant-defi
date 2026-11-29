"""Live Exchange Reconciliation Monitor (Local Ledger vs Hyperliquid Testnet Clearinghouse).

Compares local executor/risk-probe position & equity state against live exchange
``clearinghouseState`` and flags position or equity drift above configurable thresholds.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any

import httpx

TESTNET_INFO_URL = "https://api.hyperliquid-testnet.xyz/info"


def _f(v: object, default: float = 0.0) -> float:
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def reconcile_ledger_vs_exchange(
    local_positions: dict[str, float],
    local_equity_usd: float,
    exchange_positions: dict[str, float],
    exchange_equity_usd: float,
    *,
    max_pos_drift_usd: float = 25.0,
    max_eq_drift_pct: float = 1.0,
) -> dict[str, Any]:
    """Compare signed coin notional positions ($) and equity ($) between local ledger and exchange."""
    all_coins = sorted(set(local_positions) | set(exchange_positions))
    coin_drifts: list[dict[str, Any]] = []
    total_pos_drift_usd = 0.0
    breaches: list[str] = []

    for coin in all_coins:
        loc_v = _f(local_positions.get(coin))
        ex_v = _f(exchange_positions.get(coin))
        drift = abs(ex_v - loc_v)
        total_pos_drift_usd += drift
        coin_drifts.append(
            {
                "coin": coin,
                "local_notional_usd": round(loc_v, 2),
                "exchange_notional_usd": round(ex_v, 2),
                "drift_usd": round(drift, 2),
            }
        )
        if drift > max_pos_drift_usd:
            breaches.append(f"pos_drift:{coin}=${drift:.2f}>${max_pos_drift_usd:.2f}")

    eq_base = max(abs(exchange_equity_usd), abs(local_equity_usd), 1.0)
    equity_drift_usd = abs(exchange_equity_usd - local_equity_usd)
    equity_drift_pct = (equity_drift_usd / eq_base) * 100.0 if (exchange_equity_usd > 0.0 or local_equity_usd > 0.0) else 0.0
    if equity_drift_pct > max_eq_drift_pct:
        breaches.append(f"equity_drift:{equity_drift_pct:.2f}%>{max_eq_drift_pct:.2f}%")

    return {
        "ok": len(breaches) == 0,
        "breaches": breaches,
        "total_pos_drift_usd": round(total_pos_drift_usd, 2),
        "local_equity_usd": round(local_equity_usd, 2),
        "exchange_equity_usd": round(exchange_equity_usd, 2),
        "equity_drift_usd": round(equity_drift_usd, 2),
        "equity_drift_pct": round(equity_drift_pct, 3),
        "coin_drifts": coin_drifts,
    }


def _extract_exchange_state(ch: dict[str, Any]) -> tuple[dict[str, float], float]:
    ms = ch.get("marginSummary") or ch.get("crossMarginSummary") or {}
    eq = _f(ms.get("accountValue"))
    pos_map: dict[str, float] = {}
    for ap in ch.get("assetPositions") or []:
        p = (ap.get("position") if isinstance(ap, dict) else None) or {}
        coin = str(p.get("coin") or "").strip()
        if not coin:
            continue
        szi = _f(p.get("szi"))
        pval = _f(p.get("positionValue"))
        epx = _f(p.get("entryPx"))
        signed_ntl = math.copysign(abs(pval) if pval != 0.0 else abs(szi * epx), szi) if szi != 0.0 else 0.0
        if abs(signed_ntl) >= 0.01:
            pos_map[coin] = signed_ntl
    return pos_map, eq


def run_reconciliation_tick(
    client: httpx.Client | None = None,
    *,
    data_root: Path,
    account_address: str = "",
    now_ms: int | None = None,
    clearinghouse_state: dict[str, Any] | None = None,
    local_positions: dict[str, float] | None = None,
    local_equity_usd: float | None = None,
    max_pos_drift_usd: float = 25.0,
    max_eq_drift_pct: float = 1.0,
    info_url: str = TESTNET_INFO_URL,
) -> dict[str, Any]:
    """Run one reconciliation check and persist ``data_root / hl_reconciliation / latest.json``."""
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    obs_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    if local_positions is None or local_equity_usd is None:
        risk = _read_json(data_root / "hl_testnet_risk" / "latest.json") or {}
        if local_equity_usd is None:
            local_equity_usd = _f(risk.get("equity_usd"))
        if local_positions is None:
            loc_p: dict[str, float] = {}
            per_coin = risk.get("per_coin")
            if isinstance(per_coin, list):
                for row in per_coin:
                    if isinstance(row, dict) and row.get("coin"):
                        loc_p[str(row["coin"])] = _f(row.get("signed_notional_usd", row.get("notional_usd")))
            elif isinstance(per_coin, dict):
                for c, row in per_coin.items():
                    if isinstance(row, dict):
                        loc_p[str(c)] = _f(row.get("signed_notional_usd", row.get("notional_usd")))
            local_positions = loc_p

    if clearinghouse_state is None:
        if not account_address:
            raise ValueError("account_address is required when clearinghouse_state is not provided")
        from hl_quant import hl_testnet_executor as ex

        own_client = client is None
        http_client = client or httpx.Client(timeout=20.0)
        try:
            acct = ex.fetch_testnet_account(http_client, account_address)
            ex_pos = {str(k): float(v) for k, v in acct.position_notional_usd.items()}
            ex_eq = float(acct.equity_usd)
        finally:
            if own_client:
                http_client.close()
    else:
        ex_pos, ex_eq = _extract_exchange_state(clearinghouse_state)

    report = reconcile_ledger_vs_exchange(
        local_positions,
        float(local_equity_usd),
        ex_pos,
        ex_eq,
        max_pos_drift_usd=max_pos_drift_usd,
        max_eq_drift_pct=max_eq_drift_pct,
    )
    report["observed_at_ms"] = ts_ms
    report["observed_at_utc"] = obs_utc
    _write_json_atomic(data_root / "hl_reconciliation" / "latest.json", report)
    return report
