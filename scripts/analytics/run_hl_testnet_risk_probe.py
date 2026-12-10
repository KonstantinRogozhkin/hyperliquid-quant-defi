#!/usr/bin/env python3
"""Read-only 15-minute live risk probe for the Hyperliquid Testnet execution account.

Reads ``clearinghouseState`` / ``spotClearinghouseState`` / ``openOrders`` / ``metaAndAssetCtxs``
and per-position ``l2Book`` from the public Testnet ``info`` API (never signs or places orders),
compares equity with the executor's persisted high-water mark (read-only; the executor owns it),
and atomically writes ``hl_testnet_risk/latest.json`` for ``/api/v1/overview`` and ``/metrics``.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import threading
import time

import httpx
import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant import hl_post_trade_attribution as pta  # noqa: E402
from hl_quant import hl_testnet_executor as ex  # noqa: E402
from hl_quant import hl_testnet_risk as risk  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


def _strip_inline_comment(val: str) -> str:
    s = val.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in {'"', "'"}:
        return s[1:-1]
    for i, ch in enumerate(s):
        if ch == "#" and (i == 0 or s[i - 1].isspace()):
            return s[:i].strip()
    return s


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[6:].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        if k and not os.environ.get(k):
            os.environ[k] = _strip_inline_comment(v)


@app.command()
def main(
    hwm_state: Path = typer.Option(ROOT / "data/paper/hl_testnet_hwm.json", help="Executor-owned HWM state"),
    metamodel_state: Path = typer.Option(ROOT / "data/paper/hl_metamodel/state.json", help="Metamodel target weights (read-only)"),
    output_json: Path = typer.Option(ROOT / "data/paper/hl_testnet_risk/latest.json", help="Atomic risk snapshot output"),
    audit_log: Path | None = typer.Option(None, help="Optional executor audit log (defaults to hwm_state.parent / hl_testnet_audit.jsonl)"),
    mm_audit_log: Path | None = typer.Option(None, help="Optional MM audit log (defaults to hwm_state.parent / hl_mm_testnet/mm_audit.jsonl)"),
    drawdown_state: Path | None = typer.Option(
        None,
        help="Probe-owned all-time peak/max-drawdown tracker (defaults to hwm_state.parent / hl_testnet_drawdown.json)",
    ),
    max_capital_loss_pct: float | None = typer.Option(
        None, help="Executor capital-floor limit, for headroom reporting only"
    ),
) -> None:
    _load_dotenv(ROOT / ".env")
    eff_max_cap_loss = max_capital_loss_pct
    if eff_max_cap_loss is None:
        raw_env_cap = os.getenv("HL_TESTNET_MAX_CAPITAL_LOSS_PCT", "").strip()
        try:
            eff_max_cap_loss = float(raw_env_cap) if raw_env_cap else ex.RiskLimits().max_capital_loss_pct
        except ValueError:
            eff_max_cap_loss = ex.RiskLimits().max_capital_loss_pct
    account_addr = os.getenv("HL_TESTNET_ACCOUNT_ADDRESS", "").strip()
    if not account_addr:
        raise typer.BadParameter("HL_TESTNET_ACCOUNT_ADDRESS is required for the Testnet risk probe")

    cur_net_flow: float | None = None
    with httpx.Client(timeout=15.0) as client:
        account = ex.fetch_testnet_account(client, account_addr)
        asset_ctxs = risk.fetch_testnet_asset_ctxs(client)
        book_sides = risk.fetch_book_sides(client, list(account.positions_sz), open_orders=account.open_orders)
        try:
            meta = ex.fetch_testnet_meta(client)
        except Exception:
            meta = {}
        try:
            ledger = pta.fetch_all_user_ledger_updates(client, account_addr)
            cur_net_flow = pta.net_external_usdc_flow_usd(ledger, account_addr)
            if cur_net_flow is None:
                cur_net_flow = 0.0
        except Exception:
            cur_net_flow = None

    eff_mm_audit = mm_audit_log if mm_audit_log is not None else (hwm_state.parent / "hl_mm_testnet" / "mm_audit.jsonl")
    mm_order_oids = ex.load_logged_order_oids(eff_mm_audit)
    mm_recent_min_ts = int(account.observed_at_ms or time.time() * 1000) - 6 * 3_600_000
    raw_mm_coins = os.getenv("HL_MM_COINS", "")
    mm_coin_set = (
        {c.strip() for c in raw_mm_coins.split(",") if c.strip()}
        | ex.load_logged_order_coins(eff_mm_audit, min_ts_ms=mm_recent_min_ts)
        | {str(o.get("coin") or "") for o in account.open_orders if ex.safe_int(o.get("oid")) in mm_order_oids}
    )
    mm_coin_set.discard("")

    eff_metamodel_state = (
        metamodel_state if metamodel_state.is_file() else (hwm_state.parent / "hl_metamodel" / "state.json")
    )
    eff_stat_arb_state = hwm_state.parent / "hl_stat_arb_paper" / "state.json"
    eff_spot_perp_state = hwm_state.parent / "hl_spot_perp_paper" / "state.json"
    eff_xs_fshock_state = hwm_state.parent / "hl_xs_funding_shock_paper" / "state.json"
    eff_xs_fvr_state = hwm_state.parent / "hl_xs_funding_vr_paper" / "state.json"
    eff_micro_alpha_state = hwm_state.parent / "hl_micro_alpha_paper" / "state.json"
    eff_xs_meta_state = hwm_state.parent / "hl_xs_meta_combiner" / "state.json"
    target_weights: dict[str, float] | None = None
    if any(
        p.is_file()
        for p in (
            eff_metamodel_state,
            eff_stat_arb_state,
            eff_spot_perp_state,
            eff_xs_fshock_state,
            eff_xs_fvr_state,
            eff_micro_alpha_state,
            eff_xs_meta_state,
        )
    ):
        try:
            eff_src = ex.resolve_effective_signal_source(
                eff_metamodel_state,
                stat_arb_state_json=eff_stat_arb_state,
                spot_perp_state_json=eff_spot_perp_state,
                xs_funding_shock_state_json=eff_xs_fshock_state,
                xs_funding_vr_state_json=eff_xs_fvr_state,
                micro_alpha_state_json=eff_micro_alpha_state,
                xs_meta_combiner_state_json=eff_xs_meta_state,
            )
            raw_targets = ex.resolve_executor_target_weights(
                eff_metamodel_state,
                None,
                stat_arb_state_json=eff_stat_arb_state,
                spot_perp_state_json=eff_spot_perp_state,
                xs_funding_shock_state_json=eff_xs_fshock_state,
                xs_funding_vr_state_json=eff_xs_fvr_state,
                micro_alpha_state_json=eff_micro_alpha_state,
                xs_meta_combiner_state_json=eff_xs_meta_state,
            )
            if raw_targets is not None:
                def _filter_probe_weights(w_map: dict[str, float]) -> dict[str, float]:
                    out_w = {str(c): float(w) for c, w in w_map.items() if abs(float(w or 0.0)) >= 1e-4}
                    if meta:
                        out_w = {c: w for c, w in out_w.items() if c in meta and not meta[c].only_isolated}
                    if mm_coin_set:
                        out_w = {c: w for c, w in out_w.items() if c not in mm_coin_set}
                    return out_w

                raw_targets = _filter_probe_weights(raw_targets)
                limits = ex.RiskLimits()
                perp_eq = ex.effective_perp_equity_usd(account)
                mm_gross_w = (
                    sum(
                        abs(float(account.position_notional_usd.get(c, 0.0) or 0.0)) / perp_eq
                        for c in mm_coin_set
                        if abs(float(account.positions_sz.get(c, 0.0) or 0.0)) > 1e-12
                    )
                    if perp_eq > 0
                    else 0.0
                )
                base_max_gross = max(0.0, min(0.90, limits.max_gross_leverage) - mm_gross_w)
                raw_alt_env = os.getenv("HL_TESTNET_MAX_ALT_WEIGHT", "").strip()
                try:
                    alt_cap = float(raw_alt_env) if raw_alt_env else 0.08
                except ValueError:
                    alt_cap = 0.08
                cap_limits = ex.RiskLimits(
                    max_single_coin_weight=limits.max_single_coin_weight,
                    max_alt_coin_weight=alt_cap,
                )

                def _cap_no_neutralize(w_map: dict[str, float], max_gross_val: float) -> dict[str, float]:
                    capped: dict[str, float] = {}
                    for c, w in w_map.items():
                        if not math.isfinite(w) or abs(w) < 1e-4:
                            continue
                        cap = cap_limits.coin_weight_cap(c)
                        capped[c] = math.copysign(min(abs(w), cap), w) if cap > 0.0 else float(w)
                    gross_val = sum(abs(w) for w in capped.values())
                    if max_gross_val >= 0.0 and gross_val > max_gross_val + 1e-9 and gross_val > 1e-9:
                        scale = max_gross_val / gross_val
                        capped = {c: w * scale for c, w in capped.items()}
                    return {c: round(w, 6) for c, w in capped.items() if abs(w) >= 1e-4}

                if eff_src == "spot_perp":
                    target_weights = _cap_no_neutralize(raw_targets, base_max_gross)
                elif eff_src in {"spot_perp+stat_arb", "stat_arb+spot_perp"}:
                    sp_w = _filter_probe_weights(
                        ex.spot_perp_state_to_target_weights(eff_spot_perp_state)
                        if eff_spot_perp_state.is_file()
                        else {}
                    )
                    sa_w = _filter_probe_weights(
                        ex.stat_arb_state_to_target_weights(eff_stat_arb_state)
                        if eff_stat_arb_state.is_file()
                        else {}
                    )
                    sa_budget = max(0.0, base_max_gross - sum(abs(w) for w in sp_w.values()))
                    sa_neut = ex.neutralize_target_weights(
                        sa_w,
                        max_gross=sa_budget,
                        max_single_coin_weight=limits.max_single_coin_weight,
                        max_alt_coin_weight=alt_cap,
                    )
                    comb = dict(sp_w)
                    for c, w in sa_neut.items():
                        comb[c] = comb.get(c, 0.0) + w
                    target_weights = _cap_no_neutralize(comb, base_max_gross)
                else:
                    target_weights = ex.neutralize_target_weights(
                        raw_targets,
                        max_gross=base_max_gross,
                        max_single_coin_weight=limits.max_single_coin_weight,
                        max_alt_coin_weight=alt_cap,
                    )
        except Exception:
            target_weights = None

    oracle_eq = risk.oracle_adjusted_equity_usd(account, asset_ctxs)
    with ex.hwm_file_lock(hwm_state):
        stored_hwm = ex.load_high_water_mark(hwm_state)
        raw_prev_net_flow = ex.load_hwm_net_flow(hwm_state)
        prev_last_eq = ex.load_hwm_last_equity(hwm_state)
        if stored_hwm <= 0.0 and not hwm_state.is_file():
            if math.isfinite(oracle_eq) and oracle_eq > 0.0:
                ex.save_high_water_mark(
                    hwm_state, oracle_eq, net_external_flow_usd=cur_net_flow, last_equity_usd=oracle_eq
                )
                stored_hwm = oracle_eq
        else:
            prev_net_flow = raw_prev_net_flow
            if prev_net_flow is None and cur_net_flow is not None and stored_hwm > 0:
                prev_net_flow = cur_net_flow
            disk_hwm = stored_hwm
            stored_hwm = ex.flow_adjusted_high_water_mark(
                stored_hwm,
                prev_net_flow,
                cur_net_flow,
                current_equity_usd=oracle_eq,
                pre_flow_equity_usd=prev_last_eq,
            )
            eff_audit_log = audit_log if audit_log is not None else (hwm_state.parent / "hl_testnet_audit.jsonl")
            gross_ntl = ex.account_gross_notional_usd(
                account, reference_px={c: ctx.oracle_px for c, ctx in asset_ctxs.items()}
            )
            persist_ok = ex.hwm_persist_allowed(cur_net_flow, raw_prev_net_flow)
            stored_hwm, did_reanchor = ex.reanchor_hwm_after_flatten(
                hwm_state,
                eff_audit_log,
                stored_hwm=stored_hwm,
                oracle_equity_usd=oracle_eq,
                gross_notional_usd=gross_ntl,
                now_ms=account.observed_at_ms,
                net_external_flow_usd=cur_net_flow,
                persist=persist_ok,
            )
            if math.isfinite(oracle_eq) and oracle_eq > 0.0 and persist_ok:
                stored_hwm = max(stored_hwm, oracle_eq)
            if (
                not did_reanchor
                and cur_net_flow is not None
                and persist_ok
                and stored_hwm > 0.0
            ):
                flow_changed = raw_prev_net_flow is None or abs(cur_net_flow - raw_prev_net_flow) > 1e-6
                hwm_ratcheted = abs(stored_hwm - disk_hwm) > 1e-6
                eq_changed = (
                    math.isfinite(oracle_eq)
                    and oracle_eq > 0.0
                    and (prev_last_eq is None or abs(oracle_eq - prev_last_eq) > 1e-6)
                )
                if flow_changed or hwm_ratcheted or eq_changed:
                    ex.save_high_water_mark(
                        hwm_state,
                        stored_hwm,
                        net_external_flow_usd=cur_net_flow,
                        last_equity_usd=oracle_eq if (math.isfinite(oracle_eq) and oracle_eq > 0.0) else prev_last_eq,
                    )

    snapshot = risk.build_risk_snapshot(
        account,
        high_water_mark_usd=stored_hwm,
        asset_ctxs=asset_ctxs,
        book_sides=book_sides,
        target_weights=target_weights,
        foreign_coins=mm_coin_set,
    )
    pre_reanchor_hwm = 0.0
    if hwm_state.is_file():
        try:
            hwm_raw = json.loads(hwm_state.read_text(encoding="utf-8"))
            if isinstance(hwm_raw, dict) and hwm_raw.get("reanchored_at_ms") is not None:
                snapshot["hwm_reanchored_at_ms"] = int(hwm_raw["reanchored_at_ms"])
            if isinstance(hwm_raw, dict):
                pre_reanchor_hwm = float(hwm_raw.get("pre_reanchor_hwm_usd") or 0.0)
        except Exception:
            pass
    # All-time peak / true max drawdown: the executor HWM is re-anchored after a flatten cooldown,
    # so it cannot serve as a historical maximum.
    eff_audit = audit_log if audit_log is not None else (hwm_state.parent / "hl_testnet_audit.jsonl")
    dd_state = drawdown_state if drawdown_state is not None else (hwm_state.parent / "hl_testnet_drawdown.json")
    tracker_eq = oracle_eq if (math.isfinite(oracle_eq) and oracle_eq > 0.0) else account.equity_usd
    pre_reanchor_hwm = pre_reanchor_hwm if math.isfinite(pre_reanchor_hwm) else 0.0
    snapshot.update(
        risk.update_drawdown_tracker(
            dd_state,
            equity_usd=tracker_eq,
            cur_net_flow_usd=cur_net_flow,
            seed_peak_usd=max(stored_hwm, pre_reanchor_hwm),
            seed_max_drawdown_pct=risk.max_audit_drawdown_pct(eff_audit),
            now_ms=account.observed_at_ms,
        )
    )
    capital_base = cur_net_flow if cur_net_flow is not None else raw_prev_net_flow
    snapshot.update(
        risk.capital_floor_fields(tracker_eq, capital_base, max_capital_loss_pct=eff_max_cap_loss)
    )
    output_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_json.with_name(f".{output_json.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(snapshot, indent=2, default=str), encoding="utf-8")
        tmp.replace(output_json)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    from hl_quant.hl_circuit_breaker import evaluate_global_circuit_breaker  # noqa: E402

    evaluate_global_circuit_breaker(output_json.parent.parent, now_ms=account.observed_at_ms)
    typer.echo(json.dumps({k: v for k, v in snapshot.items() if k != "per_coin"}, indent=2, default=str))


if __name__ == "__main__":
    app()
