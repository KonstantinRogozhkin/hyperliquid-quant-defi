"""FinzData Creator Program & Verified Strategy MCP client.

Speaks JSON-RPC 2.0 to ``https://api.finzdata.com/mcp`` using ``hl_quant.common.http.make_client``
and provides a curated catalog of strictly IP-safe public strategies (no HyperCore MM, HIP-3,
T-KAN, or proprietary Autopilot logic) suitable for:
- Server-side point-in-time ``run_backtest`` & ``survivorship_audit``
- ``publish_strategy`` (Creator Program monthly requirement)
- ``register_strategy`` (tamper-evident hash-chained ``FinzData Verified`` forward tracking)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any

from hl_quant.common.degradation import note_degraded
from hl_quant.common.env import finzdata_api_key
from hl_quant.common.http import make_client
from hl_quant.common.io import write_json_atomic
from hl_quant.common.redaction import redact_secrets

FINZDATA_MCP_URL = "https://api.finzdata.com/mcp"
CREATOR_AGENT_NAME = "HLQuant-PublicResearch"

# Guardrail: public strategy specs/descriptions must never leak proprietary execution/alpha details.
FORBIDDEN_PUBLIC_TERMS: tuple[str, ...] = (
    "hypercore",
    "hip-3",
    "hip3",
    "t-kan",
    "tkan",
    "avellaneda",
    "autopilot",
    "promoted_alpha_pool",
    "boros",
    "hyperevm",
    "hlp_delta",
    "testnet_executor",
    "private_key",
)


@dataclass(frozen=True, slots=True)
class PublicCreatorStrategy:
    """One IP-safe public strategy spec compatible with FinzData MCP backtest/publish/verify."""

    strategy_id: str
    title: str
    description: str
    spec: dict[str, Any]
    verified_registration: dict[str, Any] | None = None


PUBLIC_CREATOR_STRATEGIES: tuple[PublicCreatorStrategy, ...] = (
    PublicCreatorStrategy(
        strategy_id="vol_scaled_quality_mom",
        title="Volatility-Scaled 12-1 Quality Momentum (Top 500)",
        description=(
            "Hypothesis: risk-adjusted intermediate momentum avoids crash-prone high-volatility winners "
            "after realistic trading costs. Falsified if forward out-of-sample deflated Sharpe <= 0 "
            "or trails equal-weight top-500 benchmark."
        ),
        spec={
            "universe": "top500",
            "signal": "expr",
            "expr": "rank(ret(252) - ret(21)) - 0.5 * rank(vol(60))",
            "rebalance": "M",
            "top_n": 30,
            "costs_bps": 15,
            "side": "long",
        },
        verified_registration={
            "agent_name": CREATOR_AGENT_NAME,
            "signal": "rank(ret(252) - ret(21)) - 0.5 * rank(vol(60))",
            "universe": "top500",
            "rebalance": "monthly",
            "side": "long",
            "top_frac": 0.06,
        },
    ),
    PublicCreatorStrategy(
        strategy_id="trend_quality_low_beta",
        title="Smooth Trend & Low-Volatility Composite (Top 500)",
        description=(
            "Hypothesis: assets with higher 6-month return per unit of realized volatility and lower "
            "short-term turbulence deliver steadier risk-adjusted returns than raw beta rallies. "
            "Falsified if forward Sharpe <= benchmark over 63+ sessions."
        ),
        spec={
            "universe": "top500",
            "signal": "expr",
            "expr": "rank(ret(126) / (vol(60) + 0.01)) - rank(vol(20))",
            "rebalance": "M",
            "top_n": 30,
            "costs_bps": 15,
            "side": "long",
        },
        verified_registration={
            "agent_name": CREATOR_AGENT_NAME,
            "signal": "rank(ret(126) / (vol(60) + 0.01)) - rank(vol(20))",
            "universe": "top500",
            "rebalance": "monthly",
            "side": "long",
            "top_frac": 0.06,
        },
    ),
    PublicCreatorStrategy(
        strategy_id="defensive_mom_ls",
        title="Dollar-Neutral Volatility-Adjusted Momentum (Top 500 L/S)",
        description=(
            "Hypothesis: going long smooth 6-1 winners while shorting volatile laggards isolates "
            "crash-hedged cross-sectional momentum. Falsified if net forward Sharpe <= 0 at 20 bps costs."
        ),
        spec={
            "universe": "top500",
            "signal": "expr",
            "expr": "rank(ret(126) - ret(21)) - rank(vol(60))",
            "rebalance": "M",
            "top_n": 25,
            "costs_bps": 20,
            "side": "long_short",
        },
        verified_registration={
            "agent_name": CREATOR_AGENT_NAME,
            "signal": "rank(ret(126) - ret(21)) - rank(vol(60))",
            "universe": "top500",
            "rebalance": "monthly",
            "side": "long_short",
            "top_frac": 0.05,
        },
    ),
    PublicCreatorStrategy(
        strategy_id="cross_asset_dual_mom",
        title="Cross-Asset 6-ETF Intermediate Momentum",
        description=(
            "Hypothesis: rotating monthly into the top 2 of SPY, QQQ, IWM, TLT, GLD, DBC captures "
            "persistent macro leadership with shallower drawdowns than holding equities alone. "
            "Falsified if forward MaxDD exceeds SPY or DSR <= 0."
        ),
        spec={
            "universe": ["SPY", "QQQ", "IWM", "TLT", "GLD", "DBC"],
            "signal": "momentum",
            "rebalance": "M",
            "top_n": 2,
            "costs_bps": 10,
            "side": "long",
        },
        verified_registration=None,
    ),
)

PUBLIC_STRATEGIES_BY_ID: dict[str, PublicCreatorStrategy] = {s.strategy_id: s for s in PUBLIC_CREATOR_STRATEGIES}


class FinzDataMcpError(RuntimeError):
    """Error raised when a FinzData MCP JSON-RPC call fails (always secret-redacted)."""

    def __init__(self, message: str) -> None:
        super().__init__(redact_secrets(message))


def assert_ip_safe_strategy(strategy: PublicCreatorStrategy) -> None:
    """Reject any public strategy whose title, description, or spec leaks proprietary terms."""
    blob = json.dumps(
        {
            "title": strategy.title,
            "description": strategy.description,
            "spec": strategy.spec,
            "verified_registration": strategy.verified_registration,
        },
        default=str,
    ).lower()
    leaked = [term for term in FORBIDDEN_PUBLIC_TERMS if term in blob]
    if leaked:
        raise ValueError(f"Strategy {strategy.strategy_id!r} contains forbidden proprietary terms: {leaked}")


def parse_mcp_tool_payload(rpc_response: Mapping[str, Any]) -> dict[str, Any]:
    """Extract the structured JSON dict from an MCP ``tools/call`` JSON-RPC response.

    FinzData frequently prepends a plain-text preview notice block before the JSON payload block;
    scan blocks in reverse order and return the first valid JSON mapping.
    """
    if "error" in rpc_response and rpc_response["error"]:
        raise FinzDataMcpError(f"FinzData MCP error: {rpc_response['error']}")
    result = rpc_response.get("result")
    if not isinstance(result, Mapping):
        raise FinzDataMcpError("FinzData MCP returned unexpected result shape")
    contents = result.get("content")
    if isinstance(contents, list):
        for item in reversed(contents):
            if not isinstance(item, Mapping):
                continue
            text = item.get("text")
            if not isinstance(text, str):
                continue
            stripped = text.strip()
            if not stripped.startswith("{"):
                continue
            try:
                parsed = json.loads(stripped)
            except ValueError as exc:
                note_degraded(__name__, "parse_mcp_json_block", exc)
                continue
            if isinstance(parsed, dict):
                return parsed
        joined = " | ".join(str(c.get("text") or "").strip() for c in contents if isinstance(c, Mapping))
        return {"ok": False, "error": {"message": redact_secrets(joined[:500]) or "empty_mcp_content"}}
    return dict(result)


def call_finzdata_mcp(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    api_key: str | None = None,
    timeout_s: float = 45.0,
    client: Any | None = None,
) -> dict[str, Any]:
    """Execute one JSON-RPC ``tools/call`` against FinzData's remote MCP server."""
    key = api_key if api_key is not None else finzdata_api_key()
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": arguments},
    }

    def _post(http_client: Any) -> dict[str, Any]:
        resp = http_client.post(FINZDATA_MCP_URL, json=body, headers=headers)
        if resp.status_code >= 400:
            raise FinzDataMcpError(f"FinzData MCP HTTP {resp.status_code} calling {tool_name}")
        return parse_mcp_tool_payload(resp.json())

    if client is not None:
        return _post(client)
    with make_client(timeout=timeout_s, retries=1) as own_client:
        return _post(own_client)


def resolve_strategies(ids: Sequence[str] | None = None) -> list[PublicCreatorStrategy]:
    if not ids:
        return list(PUBLIC_CREATOR_STRATEGIES)
    out: list[PublicCreatorStrategy] = []
    for sid in ids:
        if sid not in PUBLIC_STRATEGIES_BY_ID:
            raise ValueError(f"Unknown creator strategy {sid!r}; valid={sorted(PUBLIC_STRATEGIES_BY_ID)}")
        out.append(PUBLIC_STRATEGIES_BY_ID[sid])
    return out


def build_dated_spec(strategy: PublicCreatorStrategy, *, days: int = 175, now_utc: datetime | None = None) -> dict[str, Any]:
    """Attach a causal ``[start, end]`` window (default 175d fits FinzData's 6-month preview)."""
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    end_dt = now - timedelta(days=1)
    start_dt = end_dt - timedelta(days=max(30, int(days)))
    return {
        **strategy.spec,
        "start": start_dt.strftime("%Y-%m-%d"),
        "end": end_dt.strftime("%Y-%m-%d"),
    }


def _first_present(*values: Any) -> Any:
    """Return the first value that is not ``None`` (preserving legitimate ``0`` / ``0.0`` metrics)."""
    for value in values:
        if value is not None:
            return value
    return None


def summarize_backtest_result(strategy: PublicCreatorStrategy, payload: Mapping[str, Any]) -> dict[str, Any]:
    ok = bool(payload.get("ok"))
    raw_res = payload.get("result")
    res: Mapping[str, Any] = raw_res if isinstance(raw_res, Mapping) else {}
    raw_err = payload.get("error")
    err: Mapping[str, Any] = raw_err if isinstance(raw_err, Mapping) else {}
    raw_stats = res.get("stats")
    stats: Mapping[str, Any] = raw_stats if isinstance(raw_stats, Mapping) else res
    raw_overfit = res.get("overfitting")
    overfit: Mapping[str, Any] = raw_overfit if isinstance(raw_overfit, Mapping) else {}
    return {
        "strategy_id": strategy.strategy_id,
        "title": strategy.title,
        "ok": ok,
        "valid": res.get("valid"),
        "annual_return": _first_present(
            stats.get("cagr"), stats.get("ann_return"), stats.get("annual_return"), stats.get("return")
        ),
        "sharpe": stats.get("sharpe"),
        "dsr": _first_present(overfit.get("deflated_sharpe"), stats.get("deflated_sharpe"), stats.get("dsr")),
        "max_dd": _first_present(stats.get("max_drawdown"), stats.get("max_dd")),
        "benchmark_sharpe": stats.get("benchmark_sharpe"),
        "error": redact_secrets(str(err.get("message") or res.get("problems") or "")) or None,
    }


def record_json_entry(path: Path, entry: dict[str, Any], *, key_field: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(existing, list):
                items = [r for r in existing if isinstance(r, dict)]
        except (OSError, ValueError) as exc:
            note_degraded(__name__, "read_creator_records_list", exc)
    key_val = entry.get(key_field)
    items = [r for r in items if r.get(key_field) != key_val]
    items.append(entry)
    write_json_atomic(path, items)
    return items


def format_creator_application_email(*, handle: str, site_url: str, approach: str, name: str = "") -> str:
    """Format a ready-to-send FinzData Creator Program application email body."""
    header = f"Name: {name}\n" if name else ""
    return (
        f"Hi FinzData team,\n\n"
        f"I would like to apply for the FinzData Creator Program.\n\n"
        f"{header}"
        f"Requested handle: {handle}\n"
        f"Link to our work: {site_url}\n"
        f"Approach: {approach}\n\n"
        f"We commit to publishing at least one point-in-time, deflated-Sharpe-checked strategy per month "
        f"(and registering forward-scored signals on FinzData Verified).\n\n"
        f"Best regards,\n"
        f"{name or handle}\n"
    )


__all__ = [
    "CREATOR_AGENT_NAME",
    "FINZDATA_MCP_URL",
    "FORBIDDEN_PUBLIC_TERMS",
    "PUBLIC_CREATOR_STRATEGIES",
    "PUBLIC_STRATEGIES_BY_ID",
    "FinzDataMcpError",
    "PublicCreatorStrategy",
    "assert_ip_safe_strategy",
    "build_dated_spec",
    "call_finzdata_mcp",
    "format_creator_application_email",
    "parse_mcp_tool_payload",
    "record_json_entry",
    "resolve_strategies",
    "summarize_backtest_result",
]
