"""Read-only HLP Vault Delta-Hedge Analyzer (Modeled on Neutral Trade's JLP Delta-Neutral Vault).

Inspects the public Hyperliquid HLP vault's live ``clearinghouseState`` to compute net
directional delta per coin and outputs recommended perp hedge notionals for Autopilot's
``hlp_savings_reserve`` allocation.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any

import httpx

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
HLP_VAULT_ADDRESS = "0xdfc24b077bc1425ad1dea75bcb6f8158e10df303"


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


def analyze_hlp_vault_delta(
    clearinghouse_state: dict[str, Any],
    *,
    autopilot_hlp_alloc_usd: float = 0.0,
    top_n: int = 10,
    min_hedge_notional_usd: float = 10.0,
    vault_tvl_usd: float | None = None,
    funding_rates_hourly: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute HLP vault net directional exposure and scaled hedge notionals.

    ``funding_rates_hourly`` (coin -> current hourly perp funding rate, longs pay when positive)
    turns the hedge funding estimate into a signed, side-aware number: a SHORT hedge receives
    positive funding (negative drag = carry income) and a LONG hedge pays it. Without live rates
    the legacy conservative ``10% APR`` drag on gross executable hedge notional is kept.

    When ``vault_tvl_usd`` (from ``vaultDetails.portfolio``) is provided and exceeds the raw
    perp clearinghouse ``accountValue`` (which omits spot/parent vault collateral), uses the
    true HLP vault TVL as the denominator so ``hlp_net_directional_pct`` and hedge scaling
    are not overstated by ~3x.
    """
    margin_sum = clearinghouse_state.get("marginSummary") or clearinghouse_state.get("crossMarginSummary") or {}
    ch_equity = max(_f(margin_sum.get("accountValue")), 0.0)
    tvl_val = max(_f(vault_tvl_usd), 0.0) if vault_tvl_usd is not None else 0.0
    hlp_equity = max(ch_equity, tvl_val)
    asset_positions = clearinghouse_state.get("assetPositions") or []

    rows: list[dict[str, Any]] = []
    net_delta_usd = 0.0
    gross_ntl_usd = 0.0
    for ap in asset_positions:
        pos = (ap.get("position") if isinstance(ap, dict) else None) or {}
        coin = str(pos.get("coin") or "").strip()
        if not coin:
            continue
        szi = _f(pos.get("szi"))
        pos_val = _f(pos.get("positionValue"))
        entry_px = _f(pos.get("entryPx"))
        signed_ntl = math.copysign(abs(pos_val) if pos_val != 0.0 else abs(szi * entry_px), szi) if szi != 0.0 else 0.0
        if abs(signed_ntl) < 1.0:
            continue
        net_delta_usd += signed_ntl
        gross_ntl_usd += abs(signed_ntl)
        rows.append({"coin": coin, "signed_notional_usd": signed_ntl})

    rows.sort(key=lambda r: -abs(r["signed_notional_usd"]))
    scale = (autopilot_hlp_alloc_usd / hlp_equity) if (hlp_equity > 0.0 and autopilot_hlp_alloc_usd > 0.0) else 0.0
    recommended_hedges: list[dict[str, Any]] = []
    for r in rows[: max(1, int(top_n))]:
        hlp_ntl = r["signed_notional_usd"]
        delta_pct = (hlp_ntl / hlp_equity * 100.0) if hlp_equity > 0.0 else 0.0
        hedge_usd = -hlp_ntl * scale
        is_exec = abs(hedge_usd) >= max(0.0, float(min_hedge_notional_usd))
        recommended_hedges.append(
            {
                "coin": r["coin"],
                "hlp_signed_notional_usd": round(hlp_ntl, 2),
                "hlp_delta_pct": round(delta_pct, 3),
                "recommended_hedge_usd": round(hedge_usd, 2),
                "hedge_side": "SHORT" if hedge_usd < 0 else "LONG",
                "executable": is_exec,
            }
        )

    net_dir_pct = (net_delta_usd / hlp_equity * 100.0) if hlp_equity > 0.0 else 0.0
    exec_hedges = [h for h in recommended_hedges if h["executable"]]
    total_hedge_gross = sum(abs(h["recommended_hedge_usd"]) for h in exec_hedges)
    rates = {str(k): _f(v) for k, v in (funding_rates_hourly or {}).items()}
    live_rates_ok = bool(exec_hedges) and all(h["coin"] in rates for h in exec_hedges)
    if live_rates_ok:
        # Signed annual funding cost: a long hedge (+usd) pays +rate, a short hedge (-usd) receives it.
        est_annual_drag_usd = sum(h["recommended_hedge_usd"] * rates[h["coin"]] * 24.0 * 365.0 for h in exec_hedges)
        drag_source = "live_funding"
    else:
        # Conservative fallback (~10% APR on executable gross hedge notional) when live rates are missing.
        est_annual_drag_usd = total_hedge_gross * 0.10
        drag_source = "conservative_10pct" if exec_hedges else "no_executable_hedges"
    est_hedge_drag_apr_pct = (
        round(est_annual_drag_usd / max(autopilot_hlp_alloc_usd, 1.0) * 100.0, 2)
        if autopilot_hlp_alloc_usd > 0.0
        else 0.0
    )
    return {
        "hlp_vault_address": HLP_VAULT_ADDRESS,
        "hlp_equity_usd": round(hlp_equity, 2),
        "hlp_clearinghouse_equity_usd": round(ch_equity, 2),
        "hlp_vault_tvl_usd": round(tvl_val, 2),
        "hlp_gross_notional_usd": round(gross_ntl_usd, 2),
        "hlp_net_delta_usd": round(net_delta_usd, 2),
        "hlp_net_directional_pct": round(net_dir_pct, 3),
        "autopilot_hlp_alloc_usd": round(max(0.0, autopilot_hlp_alloc_usd), 2),
        "min_hedge_notional_usd": round(max(0.0, float(min_hedge_notional_usd)), 2),
        "executable_hedges_count": len(exec_hedges),
        "est_hedge_funding_drag_apr_pct": est_hedge_drag_apr_pct,
        "est_annual_funding_drag_usd": round(est_annual_drag_usd, 2) if autopilot_hlp_alloc_usd > 0.0 else 0.0,
        "est_hedge_funding_drag_source": drag_source,
        "recommended_hedges": recommended_hedges,
    }


def _extract_vault_tvl_usd(payload: dict[str, Any]) -> float:
    """Extract total HLP vault TVL (USD) from ``vaultDetails`` portfolio history."""
    portfolio = payload.get("portfolio")
    if isinstance(portfolio, list):
        # Prefer allTime or day full-vault accountValueHistory (excludes perp-only perpDay/perpAllTime)
        by_name: dict[str, Any] = {}
        for item in portfolio:
            if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[0], str):
                by_name[item[0]] = item[1]
        for key in ("day", "allTime", "week", "month"):
            p_data = by_name.get(key)
            if isinstance(p_data, dict):
                hist = p_data.get("accountValueHistory") or []
                if isinstance(hist, list) and hist:
                    last_pt = hist[-1]
                    if isinstance(last_pt, (list, tuple)) and len(last_pt) >= 2:
                        val = _f(last_pt[1], 0.0)
                        if val > 0.0:
                            return val
    for direct_k in ("tvl", "tvlUsd", "accountValue"):
        val = _f(payload.get(direct_k), 0.0)
        if val > 0.0:
            return val
    return 0.0


def fetch_hlp_vault_details(client: httpx.Client, *, info_url: str = HL_INFO_URL) -> tuple[list[str], float]:
    """Fetch HLP child strategy vault addresses and total vault TVL (USD) via ``vaultDetails``."""
    resp = client.post(info_url, json={"type": "vaultDetails", "vaultAddress": HLP_VAULT_ADDRESS})
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, dict):
        raise RuntimeError("Unexpected vaultDetails payload for HLP vault")
    rel = payload.get("relationship") or {}
    data = rel.get("data") if isinstance(rel, dict) else {}
    children = data.get("childAddresses") if isinstance(data, dict) else []
    child_addrs = [str(a).strip() for a in (children or []) if str(a).strip()]
    vault_tvl_usd = _extract_vault_tvl_usd(payload)
    return child_addrs, vault_tvl_usd


def fetch_perp_funding_rates_hourly(client: httpx.Client, *, info_url: str = HL_INFO_URL) -> dict[str, float] | None:
    """Best-effort ``coin -> current hourly funding rate`` map from ``metaAndAssetCtxs`` (``None`` on any failure)."""
    try:
        resp = client.post(info_url, json={"type": "metaAndAssetCtxs"})
        resp.raise_for_status()
        payload = resp.json()
        meta, ctxs = payload[0], payload[1]
        out: dict[str, float] = {}
        for asset, ctx in zip(meta.get("universe") or [], ctxs or [], strict=False):
            name = str((asset or {}).get("name") or "").strip()
            rate = _f((ctx or {}).get("funding"), float("nan"))
            if name and math.isfinite(rate):
                out[name] = rate
        return out or None
    except Exception:
        return None


def fetch_hlp_child_addresses(client: httpx.Client, *, info_url: str = HL_INFO_URL) -> list[str]:
    """Fetch HLP child strategy vault addresses via ``vaultDetails`` (raises on transport/HTTP error)."""
    child_addrs, _ = fetch_hlp_vault_details(client, info_url=info_url)
    return child_addrs


def merge_clearinghouse_states(states: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum account equity and net signed position notionals across parent + child HLP vaults."""
    total_eq = 0.0
    net_by_coin: dict[str, float] = {}
    for st in states:
        if not isinstance(st, dict):
            continue
        ms = st.get("marginSummary") or st.get("crossMarginSummary") or {}
        total_eq += max(_f(ms.get("accountValue")), 0.0)
        for ap in st.get("assetPositions") or []:
            pos = (ap.get("position") if isinstance(ap, dict) else None) or {}
            coin = str(pos.get("coin") or "").strip()
            if not coin:
                continue
            szi = _f(pos.get("szi"))
            pos_val = _f(pos.get("positionValue"))
            entry_px = _f(pos.get("entryPx"))
            signed_ntl = (
                math.copysign(abs(pos_val) if pos_val != 0.0 else abs(szi * entry_px), szi) if szi != 0.0 else 0.0
            )
            if abs(signed_ntl) >= 1.0:
                net_by_coin[coin] = net_by_coin.get(coin, 0.0) + signed_ntl
    merged_positions = [
        {
            "position": {
                "coin": coin,
                "szi": "1" if ntl > 0 else "-1",
                "positionValue": str(round(abs(ntl), 4)),
                "entryPx": str(round(abs(ntl), 4)),
            }
        }
        for coin, ntl in net_by_coin.items()
        if abs(ntl) >= 1.0
    ]
    return {"marginSummary": {"accountValue": str(round(total_eq, 2))}, "assetPositions": merged_positions}


def run_hlp_delta_hedge_tick(
    client: httpx.Client | None = None,
    *,
    data_root: Path,
    now_ms: int | None = None,
    clearinghouse_state: dict[str, Any] | None = None,
    info_url: str = HL_INFO_URL,
    funding_rates_hourly: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Fetch public HLP vault + child strategy vaults and persist ``data_root / hl_hlp_hedge / snapshot.json``."""
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    obs_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    ap_st = _read_json(data_root / "hl_autopilot" / "state.json") or {}
    direct_hlp_alloc = _f((ap_st.get("sleeve_allocations_usd") or {}).get("hlp_savings_reserve"))
    consolidated_hlp_alloc = _f(((ap_st.get("risk_telemetry") or {}).get("venue_breakdown_usd") or {}).get("HyperCore HLP Vault"))
    hlp_alloc = max(direct_hlp_alloc, consolidated_hlp_alloc)

    child_addrs: list[str] = []
    vault_tvl_usd = 0.0
    if clearinghouse_state is None:
        own_client = client is None
        http_client = client or httpx.Client(timeout=20.0)
        try:
            child_addrs, vault_tvl_usd = fetch_hlp_vault_details(http_client, info_url=info_url)
            states: list[dict[str, Any]] = []
            for addr in [HLP_VAULT_ADDRESS, *child_addrs]:
                resp = http_client.post(info_url, json={"type": "clearinghouseState", "user": addr})
                resp.raise_for_status()
                body = resp.json()
                if not isinstance(body, dict):
                    raise RuntimeError(f"Unexpected clearinghouseState payload for HLP vault {addr}")
                states.append(body)
            ch = merge_clearinghouse_states(states)
            if funding_rates_hourly is None:
                funding_rates_hourly = fetch_perp_funding_rates_hourly(http_client, info_url=info_url)
        finally:
            if own_client:
                http_client.close()
    else:
        ch = clearinghouse_state

    report = analyze_hlp_vault_delta(
        ch,
        autopilot_hlp_alloc_usd=hlp_alloc,
        vault_tvl_usd=vault_tvl_usd if vault_tvl_usd > 0.0 else None,
        funding_rates_hourly=funding_rates_hourly,
    )
    report["child_vaults_count"] = len(child_addrs)
    report["observed_at_ms"] = ts_ms
    report["observed_at_utc"] = obs_utc
    _write_json_atomic(data_root / "hl_hlp_hedge" / "snapshot.json", report)
    return report
