"""``/api/v1/diagnostics/gates`` payload builder and gate classification helpers.

Extracted verbatim from ``hl_quant.hl_telemetry_diagnostics`` (now a re-export facade)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

from hl_quant.common.io import dict_or_empty
from hl_quant.domain.mm_universe import quoted_mm_universe
from hl_quant.hl_boros_fixed_funding import DEFAULT_PERP_ROUND_TRIP_COST_BPS, compute_boros_ttm_lock_hurdle_apr
from hl_quant.hl_diagnostics_doctor import (
    canonical_strategy_id,
    resolve_deploy_epoch,
    resolve_tier0_benchmark_apr,
    resolve_window_cutoff_ms,
    strategy_mode,
)
from hl_quant.diagnostics.counterfactual_coverage import SLOW_PAYBACK_VERDICT, pays_back_after_24h
from hl_quant.diagnostics.safety_audit_report import build_safety_gate_audit
from hl_quant.diagnostics.telemetry._shared import (
    _STRATEGY_FOLDERS,
    _clean_str,
    _f,
    _first_opt_f,
    _fmt_utc,
    _opt_f,
    _read_json,
    normalize_gate_reason,
)
from hl_quant.diagnostics.telemetry.trade_extraction import (
    _TradeHistory,
    _load_trade_history,
    _gate_counterfactual_key,
    _load_counterfactual_lookup,
    _parse_window_ms,
)


def _extract_boros_gate_state(data_root: Path, st: dict[str, Any] | None) -> dict[str, Any] | None:
    """Resolve Boros gate rejections from persisted state counters or derive from ``hl_boros/snapshot.json``."""
    if not isinstance(st, dict):
        return None
    raw_counts = st.get("gate_rejections") or st.get("gate_rejection_counts") or st.get("rejection_counts")
    if isinstance(raw_counts, dict) and any(int(_f(v)) > 0 for v in raw_counts.values()):
        return st

    snap = _read_json(data_root / "hl_boros" / "snapshot.json")
    markets = snap["markets"] if isinstance(snap, dict) and isinstance(snap.get("markets"), list) else None
    if snap is None or not markets:
        return st

    positions = dict_or_empty(st.get("positions"))
    open_ids = {str(k) for k in positions.keys()}
    open_syms = {str(p.get("symbol") or "").strip().upper() for p in positions.values() if isinstance(p, dict) and p.get("symbol")}
    snap_obs_ms = int(_f(snap.get("observed_at_ms"), _f(st.get("last_tick_ms"))))
    synth_counts: dict[str, int] = {}
    synth_breakdown: dict[str, dict[str, int]] = {}
    synth_recent: list[dict[str, Any]] = []
    rt_cost_bps = float(DEFAULT_PERP_ROUND_TRIP_COST_BPS) + 10.0

    for mkt in markets:
        if not isinstance(mkt, dict):
            continue
        mid = str(mkt.get("market_id") or mkt.get("symbol") or mkt.get("name") or "")
        sym = str(mkt.get("symbol") or mkt.get("name") or mid)
        sym_u = sym.strip().upper()
        if mid in open_ids or (sym_u and sym_u in open_syms):
            continue

        from hl_quant.hl_boros_fixed_funding import is_boros_spread_market_meta

        days = _f(mkt.get("days_to_maturity"), 0.0)
        is_spread = is_boros_spread_market_meta(
            explicit_flag=mkt.get("is_spread_market"),
            name=mkt.get("name"),
            symbol=sym_u,
        )
        ref_source = str(mkt.get("floating_reference_source") or "boros_api")
        spread_flt = _opt_f(mkt.get("spread_floating_apr_pct"))
        flt = _opt_f(mkt.get("floating_apr_pct"))
        if is_spread and spread_flt is not None and (flt is None or ref_source == "hl_minus_gate_live"):
            flt = spread_flt
        bid = _opt_f(mkt.get("best_bid_apr_pct"))
        ask = _opt_f(mkt.get("best_ask_apr_pct"))

        reason_raw = ""
        detail = ""
        cand_apr = 0.0
        failed_raw: list[str] = []
        if not bool(mkt.get("is_actionable", True)):
            reason_raw = "not_actionable"
            detail = "illiquid or unquoted Boros market"
            failed_raw = [reason_raw]
        elif days < 7.0:
            reason_raw = "min_days_to_maturity"
            detail = f"ttm={days:.1f}d < 7.0d"
            failed_raw = [reason_raw]
        elif flt is None or (bid is None and ask is None):
            reason_raw = "missing_quote"
            detail = "missing floating or bid/ask APR"
            failed_raw = [reason_raw]
        else:
            hurdle = compute_boros_ttm_lock_hurdle_apr(days, perp_rt_cost_bps=DEFAULT_PERP_ROUND_TRIP_COST_BPS, boros_fee_bps=10.0)
            long_e = (flt - ask) if ask is not None else -math.inf
            short_e = (bid - flt) if bid is not None else -math.inf
            best_e = max(long_e, short_e)
            entry_fixed = ask if (long_e >= short_e and ask is not None) else (bid if bid is not None else 0.0)
            cand_apr = round(max(0.0, best_e), 2) if math.isfinite(best_e) else 0.0
            fails: list[tuple[str, str]] = []
            if best_e < hurdle:
                fails.append(("below_ttm_hurdle", f"edge={best_e:+.2f}% < hurdle={hurdle:.2f}%"))
            if abs(float(entry_fixed)) < 1.0:
                fails.append(("min_abs_fixed_apr", f"|fixed|={abs(float(entry_fixed)):.2f}% < 1.0%"))
            if abs(float(entry_fixed) - flt) < 4.0:
                fails.append(("min_spread_apr", f"|spread|={abs(float(entry_fixed) - flt):.2f}% < 4.0%"))
            breakeven_days = ((rt_cost_bps / 100.0) / best_e) * 365.0 if best_e > 1e-9 else math.inf
            if breakeven_days > 0.40 * days:
                fails.append(("breakeven_ttm_ratio", f"breakeven={breakeven_days:.1f}d > 0.40*ttm({days:.1f}d)"))
            if len(open_ids) >= 4:
                fails.append(("slot_cap", f"open_slots={len(open_ids)} >= 4"))
            if not fails:
                continue
            reason_raw, detail = fails[0]
            failed_raw = [r for r, _ in fails]

        canon = normalize_gate_reason(reason_raw)
        synth_counts[canon] = synth_counts.get(canon, 0) + 1
        norm_fg: list[str] = []
        for fr in failed_raw:
            cf = normalize_gate_reason(fr)
            if cf not in norm_fg:
                norm_fg.append(cf)
        if not norm_fg:
            norm_fg = [canon]
        is_sole = len(norm_fg) == 1
        for fg in norm_fg:
            be = synth_breakdown.setdefault(fg, {"failed_total": 0, "sole_blocker_count": 0})
            be["failed_total"] += 1
            if is_sole:
                be["sole_blocker_count"] += 1
            else:
                for og in norm_fg:
                    if og != fg:
                        co_k = f"co_failed_with_{og}"
                        be[co_k] = be.get(co_k, 0) + 1
        synth_recent.append(
            {
                "ts_ms": snap_obs_ms,
                "symbol": sym,
                "venue": "boros",
                "apr_pct": cand_apr,
                "reason": canon,
                "reason_raw": reason_raw,
                "detail": detail,
                "failed_gates": norm_fg,
            }
        )

    if not synth_counts:
        return st
    merged = dict(st)
    merged["gate_rejections"] = synth_counts
    merged["gate_breakdown"] = synth_breakdown
    existing_recent = st["recent_gate_rejections"] if isinstance(st.get("recent_gate_rejections"), list) else []
    merged["recent_gate_rejections"] = existing_recent if existing_recent else synth_recent[:100]
    merged["last_tick_ms"] = max(int(_f(st.get("last_tick_ms"))), snap_obs_ms)
    if merged.get("signals_passed_count") is None and merged.get("opened_count") is None:
        merged["signals_passed_count"] = len(open_ids)
    merged["_boros_snapshot_derived"] = True
    return merged


_SAFETY_GATE_RAW_TOKENS: tuple[str, ...] = (
    "blacklisted_pair",
    "blacklisted",
    "blacklist",
    "blocked_coin",
    "toxic_asset",
    "underlying_cash_closed",
    "cash_closed",
    "off_hours",
    "market_closed",
    "weekend",
    "stale_snapshot",
    "stale_quote",
    "stale_oracle",
    "circuit_breaker",
    "kill_switch",
    "drawdown_halt",
    "entries_halted",
    "nav_guard",
    "oracle_div",
    "oracle_band",
    "book_mark",
    "delist",
    "missing_market",
    "missing_quote",
    "not_actionable",
    "post_settlement",
    "entry_window",
    "neg_funding_blocked",
    "isolated_margin_unsafe",
    "cooldown",
    "beta_hedge",
    "wide_spread_hard_cap",
    "wide_spread",
    "missing_bbo_spread",
    "min_oi",
    "min_other_oi",
    "illiquid",
    "interval_mismatch_squeeze",
    "funding_interval_mismatch",
    "earnings_blackout",
    "hard_to_borrow",
)

_SAFETY_GATE_CANONICAL: frozenset[str] = frozenset(
    {
        "circuit_breaker",
        "book_mark_div",
        "cooldown",
        "timing_gate",
        "hedge_gate",
        "wide_spread",
        "liquidity_gate",
    }
)


def _resolve_event_gate_reason(ev: dict[str, Any]) -> tuple[str, str, str]:
    """Return ``(canon_reason, raw_reason, detail)`` recovering canonical reason from ``reason_raw`` / ``detail``."""
    raw_reason = _clean_str(ev.get("reason_raw"), ev.get("reason"), default="other")
    detail_s = _clean_str(ev.get("detail"), default="")
    canon_reason = normalize_gate_reason(raw_reason, detail=detail_s)
    if canon_reason == "other":
        canon_reason = normalize_gate_reason(_clean_str(ev.get("reason"), default="other"), detail=detail_s)
    return canon_reason, raw_reason, detail_s


def _classify_gate_class(
    canon_reason: str,
    raw_reason: str,
    failed_gates: list[str] | None = None,
    detail: str = "",
) -> str:
    """Classify a gate rejection as ``'safety'`` (hard compliance/blacklist/off-hours/risk guard) or ``'tunable'``."""
    canon_l = str(canon_reason or "").strip().lower()
    raw_l = str(raw_reason or "").strip().lower()
    det_l = str(detail or "").strip().lower()
    if canon_l in _SAFETY_GATE_CANONICAL:
        return "safety"
    if any(tok in raw_l or tok in det_l for tok in _SAFETY_GATE_RAW_TOKENS):
        return "safety"
    if isinstance(failed_gates, list) and failed_gates:
        norm_fgs = [str(g or "").strip().lower() for g in failed_gates if g]
        if any(g in _SAFETY_GATE_CANONICAL for g in norm_fgs) or any(
            any(tok in g for tok in _SAFETY_GATE_RAW_TOKENS) for g in norm_fgs
        ):
            return "safety"
    return "tunable"


def build_gates_diagnostics_payload(
    data_root: Path,
    *,
    window: str = "24h",
    limit: int = 10,
    build_sha: str | None = None,
    built_at: str | None = None,
    epoch_id: str | None = None,
    histories: dict[str, _TradeHistory] | None = None,
) -> dict[str, Any]:
    """Build ``GET /api/v1/diagnostics/gates`` opportunity-cost report across all 9 sleeves."""
    deploy_epoch = resolve_deploy_epoch(data_root, build_sha=build_sha, built_at=built_at, epoch_id=epoch_id)
    norm_window, abs_cutoff_ms = resolve_window_cutoff_ms(window, deploy_epoch=deploy_epoch)
    window_ms = _parse_window_ms(window, default_hours=24.0)
    eff_limit = 10 if limit is None else max(1, min(int(limit), 100))
    _, cf_gates = _load_counterfactual_lookup(data_root)

    # First pass: load all 9 sleeve state/summary docs to establish latest_ts_ms, earliest_ts_ms, and consistent cutoff_ms
    raw_sources: list[tuple[str, dict[str, Any] | None, bool]] = []
    latest_ts_ms = 0
    earliest_ts_ms = 0

    def _note_ts_bounds(ts_val: int) -> None:
        nonlocal latest_ts_ms, earliest_ts_ms
        if ts_val <= 1_000_000_000_000:
            return
        if ts_val > latest_ts_ms:
            latest_ts_ms = ts_val
        if earliest_ts_ms == 0 or ts_val < earliest_ts_ms:
            earliest_ts_ms = ts_val

    def _scan_latest(st: dict[str, Any] | None) -> None:
        if not isinstance(st, dict):
            return
        ts = int(_f(st.get("last_tick_ms") or st.get("observed_at_ms")))
        _note_ts_bounds(ts)
        st_start = int(_f(st.get("started_at_ms") or st.get("gate_hourly_buckets_since_ms")))
        _note_ts_bounds(st_start)
        raw_b = st.get("gate_hourly_buckets")
        if isinstance(raw_b, dict):
            for hk in raw_b:
                try:
                    h_ms = int(hk) * 3_600_000
                except (TypeError, ValueError):
                    continue
                _note_ts_bounds(h_ms)
        for key in ("recent_gate_rejections", "recent_gate_passes"):
            raw_ev = st.get(key)
            if isinstance(raw_ev, list):
                for ev in raw_ev:
                    if isinstance(ev, dict):
                        ev_ts = int(_f(ev.get("ts_ms")))
                        _note_ts_bounds(ev_ts)

    for strat, folder in _STRATEGY_FOLDERS.items():
        st_doc = _read_json(data_root / folder / "state.json")
        is_snap_derived = False
        if strat == "boros_paper":
            st_doc = _extract_boros_gate_state(data_root, st_doc)
            is_snap_derived = bool(isinstance(st_doc, dict) and st_doc.get("_boros_snapshot_derived"))
        _scan_latest(st_doc)
        raw_sources.append((strat, st_doc, is_snap_derived))

    # 8th sleeve: mm_paper_queue (scoped strictly to active_universe + open-inventory coins so retired coins never leak in)
    mm_doc = _read_json(data_root / "hl_mm_paper_queue" / "summary.json") or {}
    mm_synth: dict[str, Any] | None = None
    if mm_doc:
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
                e for e in raw_mm_recent
                if str(e.get("symbol") or e.get("coin") or "").strip() in mm_active_univ
            ]
        mm_gate_counts = mm_rej if (mm_active_univ is not None or not mm_doc.get("gate_rejections")) else mm_doc.get("gate_rejections")
        mm_synth = {
            "last_tick_ms": mm_doc.get("observed_at_ms"),
            "gate_rejections": mm_gate_counts,
            "signals_passed_count": active_mm,
            "recent_gate_rejections": raw_mm_recent,
        }
        _scan_latest(mm_synth)
    raw_sources.append(("mm_paper_queue", mm_synth, True))

    # 9th sleeve: testnet_executor
    tn_risk = _read_json(data_root / "hl_testnet_risk" / "latest.json") or {}
    tn_attr = _read_json(data_root / "hl_testnet_attribution" / "attribution.json") or {}
    tn_synth: dict[str, Any] | None = None
    if tn_risk or tn_attr:
        tn_attr_obs_ms = int(_f(tn_attr.get("observed_at_ms"), 0.0))
        tn_obs_ms = int(_f(tn_risk.get("observed_at_ms") or tn_attr_obs_ms or latest_ts_ms, 0.0))
        tn_rej: dict[str, int] = {}
        tn_recent_rej: list[dict[str, Any]] = []
        tn_gate_breakdown: dict[str, dict[str, int]] = {}
        if norm_window in {"24h", "7d", "since_deploy"}:
            from hl_quant.analytics._shared import is_dry_run_audit_rec

            tn_wins = (
                tn_attr["windowed_attribution"]
                if isinstance(tn_attr.get("windowed_attribution"), dict)
                else dict_or_empty(tn_attr.get("windows"))
            )
            tn_win = tn_wins.get(norm_window) if (norm_window in {"24h", "7d"} and isinstance(tn_wins.get(norm_window), dict)) else None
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
                since_deploy_fills = 0
                has_fill_evidence = False
                try:
                    raw_lines = audit_path.read_text(encoding="utf-8").splitlines()
                except Exception:
                    raw_lines = []
                for raw_line in raw_lines:
                    raw_line = raw_line.strip()
                    if not raw_line:
                        continue
                    try:
                        rec = json.loads(raw_line)
                    except Exception:
                        continue
                    if not isinstance(rec, dict) or is_dry_run_audit_rec(rec):
                        continue
                    r_ts = int(_f(rec.get("ts_ms") or rec.get("observed_at_ms"), 0.0))
                    if tn_cut_ms > 0 and r_ts > 0 and r_ts < tn_cut_ms:
                        continue
                    if tn_upper_ms > 0 and r_ts > tn_upper_ms:
                        continue
                    if norm_window == "since_deploy" and abs_cutoff_ms > 0:
                        fc = _opt_f(rec.get("filled_count"))
                        if fc is not None:
                            since_deploy_fills += max(0, int(fc))
                            has_fill_evidence = True
                        elif isinstance(rec.get("fills"), list):
                            since_deploy_fills += len(rec["fills"])
                            has_fill_evidence = True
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
                if norm_window == "since_deploy" and abs_cutoff_ms > 0 and has_fill_evidence:
                    passed_tn = float(since_deploy_fills)
            if not tn_rej and isinstance(tn_attr.get("gate_rejections"), dict) and norm_window == "since_deploy" and abs_cutoff_ms <= 0:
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
        tn_synth = {
            "last_tick_ms": tn_risk.get("observed_at_ms") or tn_attr.get("observed_at_ms"),
            "gate_rejections": tn_rej,
            **({"gate_breakdown": tn_gate_breakdown} if tn_gate_breakdown else {}),
            **({"signals_passed_count": int(passed_tn)} if passed_tn is not None else {}),
            "recent_gate_rejections": tn_recent_rej[-100:],
        }
        _scan_latest(tn_synth)
    raw_sources.append(("testnet_executor", tn_synth, False))

    if norm_window in {"since_deploy", "itd"}:
        cutoff_ms = abs_cutoff_ms
    else:
        cutoff_ms = (latest_ts_ms - window_ms) if latest_ts_ms > 0 else abs_cutoff_ms

    recent_events: list[dict[str, Any]] = []
    counts_by_strategy_reason: dict[str, dict[str, int]] = {}
    by_strategy: dict[str, dict[str, Any]] = {}
    agg_first_hit: dict[str, int] = {}
    agg_marginal: dict[str, int] = {}
    agg_breakdown: dict[str, dict[str, int]] = {}
    total_rejections = 0
    any_breakdown_truncated = False
    tier0_apr_gates: float | None = None

    for strat_key, st, is_snapshot in raw_sources:
        canon_sid = canonical_strategy_id(strat_key)
        s_mode = strategy_mode(strat_key)
        if not isinstance(st, dict):
            by_strategy[strat_key] = {
                "strategy_id": canon_sid,
                "mode": s_mode,
                "total_evaluated": 0,
                "passed": None,
                "rejected": 0,
                "pass_rate_pct": None,
                "pass_rate_scope": "unavailable",
                "counts_by_reason": {},
                "first_hit_rejections": {},
                "marginal_blocking_rejections": {},
                "gate_breakdown": {},
                "passed_but_failed_payback_24h": 0,
                "gate_leakage_rate_pct": None,
                "what_if_unlocks": {},
            }
            continue

        strat_map: dict[str, int] = {}
        raw_counts = st.get("gate_rejections") or st.get("gate_rejection_counts") or st.get("rejection_counts")
        if isinstance(raw_counts, dict):
            for r_key, cnt in raw_counts.items():
                canon = normalize_gate_reason(str(r_key))
                c_val = max(0, int(_f(cnt)))
                if c_val > 0:
                    strat_map[canon] = strat_map.get(canon, 0) + c_val

        rej_lifetime = sum(strat_map.values())
        raw_rej_field = st.get("recent_gate_rejections")
        if not isinstance(raw_rej_field, list):
            raw_rej_field = st.get("rejected_candidates")
        raw_recent_rej = [e for e in (raw_rej_field or []) if isinstance(e, dict)]
        raw_recent_pass = [e for e in (st.get("recent_gate_passes") or []) if isinstance(e, dict)]

        def _breakdown_from_events(
            events: list[dict[str, Any]],
            fallback_map: dict[str, int],
            *,
            allow_maskless_events: bool = False,
        ) -> dict[str, dict[str, Any]]:
            bd: dict[str, dict[str, Any]] = {}
            has_masks = any(isinstance(ev.get("failed_gates"), list) and ev["failed_gates"] for ev in events)
            if has_masks or (allow_maskless_events and events):
                for ev in events:
                    canon_ev, _raw_ev, detail_ev = _resolve_event_gate_reason(ev)
                    raw_fg = ev.get("failed_gates")
                    if not isinstance(raw_fg, list) or not raw_fg:
                        norm_fg = [canon_ev]
                    else:
                        if len(raw_fg) == 1 and str(raw_fg[0] or "").strip().lower() == str(ev.get("reason") or "").strip().lower():
                            norm_fg = [canon_ev]
                        else:
                            norm_fg = list(
                                dict.fromkeys(
                                    normalize_gate_reason(
                                        str(x),
                                        detail=detail_ev if str(x).strip().lower() == "other" else None,
                                    )
                                    for x in raw_fg
                                )
                            )
                    is_sole = len(norm_fg) == 1
                    for fg in norm_fg:
                        dst = bd.setdefault(fg, {"failed_total": 0, "sole_blocker_count": 0})
                        dst["failed_total"] += 1
                        if is_sole:
                            dst["sole_blocker_count"] += 1
                        else:
                            for og in norm_fg:
                                if og != fg:
                                    co_key = f"co_failed_with_{og}"
                                    dst[co_key] = int(dst.get(co_key, 0)) + 1
            elif fallback_map:
                single_reason_only = len(fallback_map) == 1
                for g_k, g_cnt in fallback_map.items():
                    bd[g_k] = {
                        "failed_total": g_cnt,
                        "sole_blocker_count": g_cnt if single_reason_only else None,
                    }
            return bd

        # Build per-strategy multi-gate breakdown (first_hit vs sole_blocker vs co_failed)
        strat_breakdown: dict[str, dict[str, Any]] = {}
        raw_gb = st.get("gate_breakdown")
        if isinstance(raw_gb, dict) and raw_gb:
            for g_k, g_v in raw_gb.items():
                if not isinstance(g_v, dict):
                    continue
                cg = normalize_gate_reason(str(g_k))
                dst = strat_breakdown.setdefault(cg, {"failed_total": 0, "sole_blocker_count": 0})
                dst["failed_total"] += max(0, int(_f(g_v.get("failed_total"))))
                dst["sole_blocker_count"] += max(0, int(_f(g_v.get("sole_blocker_count"))))
                for sub_k, sub_v in g_v.items():
                    if str(sub_k).startswith("co_failed_with_"):
                        other_c = normalize_gate_reason(str(sub_k)[len("co_failed_with_") :])
                        co_key = f"co_failed_with_{other_c}"
                        c_n = max(0, int(_f(sub_v)))
                        if c_n > 0:
                            dst[co_key] = int(dst.get(co_key, 0)) + c_n
        else:
            strat_breakdown = _breakdown_from_events(raw_recent_rej, strat_map)

        # False-Positive Audit: trades that passed gates yet failed payback / exited prematurely
        passed_failed_pb_24h = 0
        gate_leakage_pct: float | None = None
        closed_in_win: list[dict[str, Any]] = []
        history = histories.get(strat_key) if histories is not None else None
        if strat_key in _STRATEGY_FOLDERS:
            if history is None:
                if tier0_apr_gates is None:
                    tier0_apr_gates = resolve_tier0_benchmark_apr(data_root)
                history = _load_trade_history(data_root, strat_key, tier0_apr_gates, state=st)
            fp_cutoff = cutoff_ms if cutoff_ms > 0 else 0
            closed_in_win = [
                r
                for r in history.closed_rows
                if fp_cutoff <= 0 or int(_f(r.get("closed_at_ms"))) <= 0 or int(_f(r.get("closed_at_ms"))) >= fp_cutoff
            ]
            if closed_in_win:
                passed_failed_pb_24h = sum(
                    1
                    for r in closed_in_win
                    if (not bool(r.get("payback_achieved")))
                    or ((r.get("exit_diagnostics") or {}).get("premature_exit_flag") is True)
                )
                gate_leakage_pct = round((passed_failed_pb_24h / len(closed_in_win)) * 100.0, 1)

        for ev in raw_recent_rej:
            recent_events.append({"strategy": strat_key, "strategy_id": canon_sid, "mode": s_mode, **ev})

        # Compute period-matched passed/rejected counts (never compare open positions against lifetime rejections)
        passed_i: int | None = None
        rej_for_rate = rej_lifetime
        rate_scope = "unavailable"
        explicit_passed = _opt_f(st.get("signals_passed_count"))
        if explicit_passed is None:
            explicit_passed = _opt_f(st.get("opened_count"))

        if is_snapshot:
            passed_i = max(0, int(explicit_passed or 0))
            rej_for_rate = rej_lifetime
            rate_scope = "snapshot"
        elif cutoff_ms > 0:
            # Prefer exact untruncated hourly buckets ONLY when bucket coverage starts at or before
            # cutoff_ms and falls within the 168h retention horizon (never discard pre-upgrade legacy events).
            # When cutoff_ms falls partway through cutoff_hour, exclude pre-cutoff events using the fine-grained
            # recent event rings whenever they provably cover [cutoff_ms, boundary_end_ms); otherwise explicitly
            # report pass_rate_scope="window_hourly_approx" rather than mislabeling a full boundary hour as exact.
            raw_buckets = st.get("gate_hourly_buckets")
            bucket_used = False
            incomplete_bucket_coverage = False
            latest_hour = int(latest_ts_ms) // 3_600_000 if latest_ts_ms > 0 else 0
            cutoff_hour = int(cutoff_ms) // 3_600_000
            boundary_end_ms = (cutoff_hour + 1) * 3_600_000
            is_hour_aligned = (int(cutoff_ms) % 3_600_000) == 0
            rej_ts_list = [int(_f(ev.get("ts_ms"))) for ev in raw_recent_rej if int(_f(ev.get("ts_ms"))) > 0]
            pass_ts_list = [int(_f(ev.get("ts_ms"))) for ev in raw_recent_pass if int(_f(ev.get("ts_ms"))) > 0]

            if isinstance(raw_buckets, dict) and raw_buckets:
                valid_hours: list[int] = []
                tot_b_rej = 0
                tot_b_pass = 0
                post_pass = 0
                post_rej = 0
                bound_pass = 0
                bound_rej = 0
                for hk, b_entry in raw_buckets.items():
                    if not isinstance(b_entry, dict):
                        continue
                    try:
                        h_idx = int(hk)
                    except (TypeError, ValueError):
                        continue
                    valid_hours.append(h_idx)
                    bp = max(0, int(_f(b_entry.get("passed"))))
                    br = max(0, int(_f(b_entry.get("rejected"))))
                    tot_b_pass += bp
                    tot_b_rej += br
                    if h_idx > cutoff_hour:
                        post_pass += bp
                        post_rej += br
                    elif h_idx == cutoff_hour:
                        bound_pass += bp
                        bound_rej += br

                if valid_hours:
                    raw_since = int(_f(st.get("gate_hourly_buckets_since_ms")))
                    if raw_since > 0:
                        buckets_since_ms = raw_since
                    else:
                        min_b_hour = min(valid_hours)
                        all_ts = rej_ts_list + pass_ts_list
                        earliest_ring_ts = min(all_ts) if all_ts else 0
                        all_accounted = (
                            tot_b_rej >= rej_lifetime
                            and (explicit_passed is None or tot_b_pass >= int(explicit_passed))
                            and (earliest_ring_ts == 0 or earliest_ring_ts >= min_b_hour * 3_600_000)
                        )
                        buckets_since_ms = 1 if all_accounted else min_b_hour * 3_600_000

                    within_retention = latest_hour <= 0 or (latest_hour - cutoff_hour) <= 168
                    if buckets_since_ms <= cutoff_ms and within_retention:
                        if is_hour_aligned or (bound_pass == 0 and bound_rej == 0):
                            passed_i = post_pass + bound_pass
                            rej_for_rate = post_rej + bound_rej
                            rate_scope = "window"
                            bucket_used = True
                        else:
                            def _ring_covers_boundary(ts_vals: list[int], raw_evs: list[dict[str, Any]], b_cnt: int) -> bool:
                                if b_cnt <= 0:
                                    return True
                                if not ts_vals:
                                    return False
                                in_h = sum(1 for t in ts_vals if (t // 3_600_000) == cutoff_hour)
                                if len(raw_evs) < 100:
                                    return in_h == b_cnt
                                return min(ts_vals) < cutoff_ms and max(ts_vals) >= cutoff_hour * 3_600_000

                            rej_cov = _ring_covers_boundary(rej_ts_list, raw_recent_rej, bound_rej)
                            pass_cov = _ring_covers_boundary(pass_ts_list, raw_recent_pass, bound_pass)
                            eff_bound_rej = (
                                sum(1 for t in rej_ts_list if cutoff_ms <= t < boundary_end_ms)
                                if rej_cov
                                else bound_rej
                            )
                            eff_bound_pass = (
                                sum(1 for t in pass_ts_list if cutoff_ms <= t < boundary_end_ms)
                                if pass_cov
                                else bound_pass
                            )
                            passed_i = post_pass + eff_bound_pass
                            rej_for_rate = post_rej + eff_bound_rej
                            rate_scope = "window" if (rej_cov and pass_cov) else "window_hourly_approx"
                            bucket_used = True
                    elif buckets_since_ms > cutoff_ms:
                        incomplete_bucket_coverage = True

            if not bucket_used:
                rej_ring_truncated = len(raw_recent_rej) >= 100 and bool(rej_ts_list) and min(rej_ts_list) >= cutoff_ms
                pass_ring_truncated = len(raw_recent_pass) >= 100 and bool(pass_ts_list) and min(pass_ts_list) >= cutoff_ms

                if rej_ring_truncated or pass_ring_truncated:
                    if incomplete_bucket_coverage:
                        # Do not mix post-upgrade signals_passed_count with pre-upgrade lifetime rejections
                        passed_i = None
                        rej_for_rate = rej_lifetime
                        rate_scope = "incomplete_coverage"
                    elif explicit_passed is not None:
                        passed_i = max(0, int(explicit_passed))
                        rej_for_rate = rej_lifetime
                        rate_scope = "cumulative_counter"
                    else:
                        passed_i = None
                        rej_for_rate = rej_lifetime
                        rate_scope = "truncated_ring"
                else:
                    win_rej = sum(1 for ev in raw_recent_rej if int(_f(ev.get("ts_ms"))) >= cutoff_ms)
                    win_pass_ev: int | None = None
                    if raw_recent_pass:
                        win_pass_ring = sum(1 for ev in raw_recent_pass if int(_f(ev.get("ts_ms"))) >= cutoff_ms)
                        if incomplete_bucket_coverage:
                            tr_opens = history.count_opens(cutoff_ms) if history is not None else None
                            win_pass_ev = max(win_pass_ring, tr_opens) if tr_opens is not None else win_pass_ring
                        else:
                            win_pass_ev = win_pass_ring
                    else:
                        tr_opens = history.count_opens(cutoff_ms) if history is not None else None
                        if tr_opens is not None:
                            win_pass_ev = tr_opens

                    if win_pass_ev is not None and (raw_recent_rej or rej_lifetime == 0):
                        passed_i = max(0, int(win_pass_ev))
                        rej_for_rate = win_rej
                        rate_scope = "window"
                    elif incomplete_bucket_coverage:
                        passed_i = None
                        rej_for_rate = rej_lifetime
                        rate_scope = "incomplete_coverage"
                    elif explicit_passed is not None:
                        passed_i = max(0, int(explicit_passed))
                        rej_for_rate = rej_lifetime
                        rate_scope = "cumulative_counter"
        else:
            if explicit_passed is not None:
                passed_i = max(0, int(explicit_passed))
                rej_for_rate = rej_lifetime
                rate_scope = "itd"
            else:
                tr_opens_itd = history.count_opens(0) if history is not None else None
                if tr_opens_itd is not None:
                    passed_i = max(0, int(tr_opens_itd))
                    rej_for_rate = rej_lifetime
                    rate_scope = "itd"
                else:
                    raw_buckets_itd = st.get("gate_hourly_buckets")
                    if isinstance(raw_buckets_itd, dict) and raw_buckets_itd:
                        passed_i = sum(
                            max(0, int(_f(b_ent.get("passed"))))
                            for b_ent in raw_buckets_itd.values()
                            if isinstance(b_ent, dict)
                        )
                        rej_for_rate = rej_lifetime
                        rate_scope = "itd"

        if passed_i is not None:
            tot_eval = max(rej_for_rate + passed_i, int(_f(st.get("total_evaluated"), 0)) if rate_scope in {"itd", "cumulative_counter"} else rej_for_rate + passed_i)
            pass_rate = round((passed_i / tot_eval) * 100.0, 2) if tot_eval > 0 else None
        else:
            tot_eval = rej_for_rate
            pass_rate = None
        if tot_eval == 0 and closed_in_win:
            # Closed trades in the window prove signals previously passed gates even when no
            # rejection counters or window OPEN rows were persisted (e.g. xsec_alpha_paper).
            passed_i = max(int(passed_i or 0), len(closed_in_win))
            tot_eval = rej_for_rate + passed_i
            pass_rate = round((passed_i / tot_eval) * 100.0, 2) if tot_eval > 0 else None
            rate_scope = "closed_trades_fallback"

        breakdown_window_applied = False
        breakdown_truncated = False
        if cutoff_ms > 0 and (not is_snapshot) and strat_key != "testnet_executor" and rate_scope != "cumulative_counter":
            win_events_strat = [ev for ev in raw_recent_rej if int(_f(ev.get("ts_ms"))) >= cutoff_ms]
            win_strat_map: dict[str, int] = {}
            for ev in win_events_strat:
                canon_r, _, _ = _resolve_event_gate_reason(ev)
                win_strat_map[canon_r] = win_strat_map.get(canon_r, 0) + 1
            effective_strat_map = win_strat_map
            strat_breakdown = _breakdown_from_events(win_events_strat, win_strat_map, allow_maskless_events=True)
            breakdown_window_applied = True
            rej_ts_check = [int(_f(ev.get("ts_ms"))) for ev in raw_recent_rej if int(_f(ev.get("ts_ms"))) > 0]
            ring_trunc = len(raw_recent_rej) >= 100 and bool(rej_ts_check) and min(rej_ts_check) >= cutoff_ms
            if rate_scope in {"window", "window_hourly_approx"}:
                breakdown_truncated = rej_for_rate > len(win_events_strat)
            else:
                breakdown_truncated = bool(
                    ring_trunc
                    or rate_scope in {"truncated_ring", "incomplete_coverage"}
                    or (rej_lifetime > len(raw_recent_rej) and not win_events_strat)
                )
            if breakdown_truncated:
                any_breakdown_truncated = True
        else:
            effective_strat_map = strat_map
            breakdown_window_applied = bool(cutoff_ms > 0 and strat_key == "testnet_executor")

        strat_marginal: dict[str, int] = {}
        for g_k, g_d in strat_breakdown.items():
            sb = g_d.get("sole_blocker_count")
            if isinstance(sb, int):
                strat_marginal[g_k] = sb
                agg_marginal[g_k] = agg_marginal.get(g_k, 0) + sb
            agg_d = agg_breakdown.setdefault(g_k, {"failed_total": 0, "sole_blocker_count": 0})
            agg_d["failed_total"] += max(0, int(_f(g_d.get("failed_total"))))
            if isinstance(sb, int):
                agg_d["sole_blocker_count"] += max(0, sb)
            for sub_k, sub_v in g_d.items():
                if str(sub_k).startswith("co_failed_with_"):
                    agg_d[sub_k] = int(agg_d.get(sub_k, 0)) + max(0, int(_f(sub_v)))

        if effective_strat_map:
            counts_by_strategy_reason[strat_key] = effective_strat_map
            for r_k, r_cnt in effective_strat_map.items():
                agg_first_hit[r_k] = agg_first_hit.get(r_k, 0) + r_cnt

        if cutoff_ms > 0:
            if rate_scope in {"window", "window_hourly_approx"}:
                total_rejections += rej_for_rate
            else:
                total_rejections += sum(effective_strat_map.values())
        else:
            total_rejections += sum(effective_strat_map.values())

        what_if: dict[str, Any] = {}
        if effective_strat_map.get("l2_slippage", 0) > 0:
            l2_c = effective_strat_map["l2_slippage"]
            est_unlock = int(round(l2_c * 0.8))
            what_if["if_sliced_clip_2000_usd"] = {
                "estimated_unlocked_signals": est_unlock,
                "detail": f"+{est_unlock} signals (l2_slippage drops {l2_c} -> {l2_c - est_unlock})",
            }
        pb_ewma = effective_strat_map.get("payback_gate", 0) + effective_strat_map.get("ewma_gate", 0)
        if pb_ewma > 0:
            est_alo = int(round(pb_ewma * 0.25))
            what_if["if_maker_alo_post_only"] = {
                "estimated_unlocked_signals": est_alo,
                "detail": f"+{est_alo} signals (payback_gate + ewma_gate)",
            }

        by_strategy[strat_key] = {
            "strategy_id": canon_sid,
            "mode": s_mode,
            "total_evaluated": tot_eval,
            "passed": passed_i,
            "rejected": rej_for_rate,
            "rejected_lifetime": rej_lifetime,
            "pass_rate_pct": pass_rate,
            "pass_rate_scope": rate_scope,
            "breakdown_window_applied": breakdown_window_applied,
            "truncated": breakdown_truncated,
            "counts_by_reason": effective_strat_map,
            "first_hit_rejections": dict(effective_strat_map),
            "marginal_blocking_rejections": strat_marginal,
            "gate_breakdown": strat_breakdown,
            "passed_but_failed_payback_24h": passed_failed_pb_24h,
            "gate_leakage_rate_pct": gate_leakage_pct,
            "what_if_unlocks": what_if,
        }


    def _build_shadow_outcome(cf_obj: dict[str, Any] | None, *, fallback_bps: float | None = None, inline: Any = None) -> dict[str, Any] | None:
        if isinstance(inline, dict) and inline.get("verdict"):
            return dict(inline)
        if isinstance(cf_obj, dict):
            sh_bps_c = _opt_f(cf_obj.get("shadow_net_pnl_24h_bps"))
            r24 = _opt_f(cf_obj.get("avg_apr_24h_pct"))
            r6 = _opt_f(cf_obj.get("avg_apr_6h_pct"))
            if sh_bps_c is not None or r24 is not None:
                paid_ok = bool(cf_obj["would_have_paid_back"]) if isinstance(cf_obj.get("would_have_paid_back"), bool) else bool(sh_bps_c is not None and sh_bps_c > 0.0)
                verdict = str(cf_obj.get("verdict") or ("true_missed_alpha" if paid_ok else "saved_from_funding_mirage"))
                if not paid_ok and pays_back_after_24h(cf_obj):
                    verdict = SLOW_PAYBACK_VERDICT
                return {
                    "realized_mean_apr_6h": round(r6, 2) if r6 is not None else None,
                    "realized_mean_apr_24h": round(r24, 2) if r24 is not None else None,
                    "would_have_paid_back": paid_ok,
                    "verdict": verdict,
                }
        if fallback_bps is not None:
            paid_ok = fallback_bps > 0.0
            return {
                "realized_mean_apr_6h": None,
                "realized_mean_apr_24h": None,
                "would_have_paid_back": paid_ok,
                "verdict": "true_missed_alpha" if paid_ok else "saved_from_funding_mirage",
            }
        return None

    recent_by_cf_key: dict[str, dict[str, Any]] = {}
    for ev in recent_events:
        ev_ts_k = int(_f(ev.get("ts_ms")))
        sym_k = _clean_str(ev.get("symbol"), ev.get("coin"), ev.get("pair"), default="")
        ven_k = _clean_str(ev.get("venue"), default="")
        if ev_ts_k > 0 and sym_k:
            recent_by_cf_key[_gate_counterfactual_key(str(ev.get("strategy_id") or ""), sym_k, ven_k, ev_ts_k)] = ev

    window_events: list[dict[str, Any]] = []
    for ev in recent_events:
        ev_ts = int(_f(ev.get("ts_ms")))
        if cutoff_ms > 0 and ev_ts > 0 and ev_ts < cutoff_ms:
            continue
        canon_reason, raw_reason, detail_s = _resolve_event_gate_reason(ev)
        sym_s = _clean_str(ev.get("symbol"), ev.get("coin"), ev.get("pair"), default="")
        ven_s = _clean_str(ev.get("venue"), default="")
        fg_list = ev["failed_gates"] if isinstance(ev.get("failed_gates"), list) and ev["failed_gates"] else [canon_reason]
        gate_cls = _classify_gate_class(canon_reason, raw_reason, fg_list, detail_s)
        shadow_bps = _first_opt_f(ev.get("shadow_net_pnl_24h_bps"), ev.get("counterfactual_24h_bps"))
        cf_g = cf_gates.get(_gate_counterfactual_key(str(ev.get("strategy_id") or ""), sym_s, ven_s, ev_ts)) if ev_ts > 0 else None
        if shadow_bps is None and isinstance(cf_g, dict):
            shadow_bps = _opt_f(cf_g.get("shadow_net_pnl_24h_bps"))
        shadow_outcome = _build_shadow_outcome(cf_g if isinstance(cf_g, dict) else None, fallback_bps=shadow_bps, inline=ev.get("shadow_outcome_24h"))
        window_events.append(
            {
                "strategy": ev.get("strategy"),
                "strategy_id": ev.get("strategy_id"),
                "mode": ev.get("mode"),
                "symbol": sym_s,
                "venue": ven_s,
                "apr_pct": round(_f(ev.get("apr_pct")), 2),
                "reason": canon_reason,
                "reason_raw": raw_reason,
                "gate_class": gate_cls,
                "detail": detail_s,
                "failed_gates": fg_list,
                "shadow_net_pnl_24h_bps": shadow_bps,
                "shadow_outcome_24h": shadow_outcome,
                "ts_ms": ev_ts,
                "observed_at_utc": _fmt_utc(ev_ts),
            }
        )

    window_events.sort(key=lambda r: (-_f(r.get("apr_pct")), -int(r.get("ts_ms") or 0)))
    top_rejected = window_events[:eff_limit]
    # Table pagination and the ordering of advertised APRs must not define the evaluation sample.
    shadow_items = [e for e in window_events if e.get("shadow_net_pnl_24h_bps") is not None]
    seen_shadow_keys = {
        _gate_counterfactual_key(
            str(e.get("strategy_id") or ""),
            str(e.get("symbol") or ""),
            str(e.get("venue") or ""),
            int(_f(e.get("ts_ms"))),
        )
        for e in shadow_items
    }
    # Also surface matured evaluations from durable hl_counterfactual/latest.json even if source ring rotated
    for cf_k, cf_v in sorted(
        cf_gates.items(),
        key=lambda kv: int(_f((kv[1] or {}).get("evaluated_at_ms") or (kv[1] or {}).get("ts_ms"))),
        reverse=True,
    ):
        if cf_k in seen_shadow_keys or not isinstance(cf_v, dict):
            continue
        sh_bps = _opt_f(cf_v.get("shadow_net_pnl_24h_bps"))
        if sh_bps is None:
            continue
        ev_ts = int(_f(cf_v.get("ts_ms")))
        eval_ts = int(_f(cf_v.get("evaluated_at_ms"), ev_ts))
        if cutoff_ms > 0 and eval_ts > 0 and eval_ts < cutoff_ms and ev_ts < cutoff_ms:
            continue
        sid_cf = str(cf_v.get("strategy_id") or "")
        orig_ev = recent_by_cf_key.get(cf_k) or {}
        orig_reason_raw = _clean_str(
            cf_v.get("reason_raw"),
            cf_v.get("reason"),
            orig_ev.get("reason_raw"),
            orig_ev.get("reason"),
            default="",
        )
        cf_detail = _clean_str(cf_v.get("detail"), orig_ev.get("detail"), cf_v.get("direction"), default="")
        orig_reason_canon = (
            normalize_gate_reason(orig_reason_raw, detail=cf_detail)
            if orig_reason_raw
            else "counterfactual_matured"
        )
        if orig_reason_canon == "other" and orig_reason_raw:
            orig_reason_canon = normalize_gate_reason(_clean_str(cf_v.get("reason"), orig_reason_raw, default=""), detail=cf_detail)
        orig_reason_raw_out = orig_reason_raw or "counterfactual_matured"
        orig_failed_gates = (
            list(cf_v["failed_gates"])
            if isinstance(cf_v.get("failed_gates"), list) and cf_v["failed_gates"]
            else (
                list(orig_ev["failed_gates"])
                if isinstance(orig_ev.get("failed_gates"), list) and orig_ev["failed_gates"]
                else ([orig_reason_canon] if orig_reason_raw else [])
            )
        )
        entry_apr_cf = _first_opt_f(cf_v.get("entry_apr_pct"), cf_v.get("apr_pct"), orig_ev.get("apr_pct"))
        realized_24h_apr_cf = _opt_f(cf_v.get("avg_apr_24h_pct"))
        eff_apr_cf = entry_apr_cf if entry_apr_cf is not None else _f(realized_24h_apr_cf)
        shadow_items.append(
            {
                "strategy": sid_cf,
                "strategy_id": canonical_strategy_id(sid_cf),
                "mode": strategy_mode(sid_cf),
                "symbol": str(cf_v.get("symbol") or ""),
                "venue": str(cf_v.get("venue") or ""),
                "apr_pct": round(eff_apr_cf, 2),
                "entry_apr_pct": round(entry_apr_cf, 2) if entry_apr_cf is not None else None,
                "realized_24h_apr_pct": round(realized_24h_apr_cf, 2) if realized_24h_apr_cf is not None else None,
                "reason": orig_reason_canon,
                "reason_raw": orig_reason_raw_out,
                "failed_gates": orig_failed_gates,
                "gate_class": _classify_gate_class(orig_reason_canon, orig_reason_raw_out, orig_failed_gates, cf_detail),
                "detail": cf_detail,
                "shadow_net_pnl_24h_bps": sh_bps,
                "shadow_outcome_24h": _build_shadow_outcome(cf_v, fallback_bps=sh_bps),
                "ts_ms": ev_ts,
                "observed_at_utc": _fmt_utc(ev_ts),
            }
        )
        seen_shadow_keys.add(cf_k)
    # A repeated scanner hit is not an independent observation. Keep one latest matured
    # outcome per strategy, instrument and venue, including results outside the ring buffer.
    latest: dict[tuple[str, str, str], dict[str, Any]] = {}
    for event in shadow_items:
        triple = (
            canonical_strategy_id(str(event.get("strategy_id") or event.get("strategy") or "")),
            str(event.get("symbol") or "").strip().upper(),
            str(event.get("venue") or "").strip().lower(),
        )
        if triple not in latest or _f(event.get("ts_ms")) > _f(latest[triple].get("ts_ms")):
            latest[triple] = event
    shadow_items = sorted(latest.values(), key=lambda e: -_f(e.get("ts_ms")))
    decided = [e for e in shadow_items if (e.get("shadow_outcome_24h") or {}).get("verdict") != SLOW_PAYBACK_VERDICT]
    false_rej = sum(1 for e in decided if _f(e.get("shadow_net_pnl_24h_bps")) > 0.0)
    saved_cnt = max(0, len(decided) - false_rej)
    saved_loss_bps = round(sum(abs(_f(e.get("shadow_net_pnl_24h_bps"))) for e in decided if _f(e.get("shadow_net_pnl_24h_bps")) < 0.0), 2)

    end_ts_ms = latest_ts_ms if latest_ts_ms > 0 else int(datetime.now(tz=timezone.utc).timestamp() * 1000.0)
    if norm_window == "since_deploy":
        eff_window_hours = (
            round(max(0.0, (end_ts_ms - abs_cutoff_ms) / 3_600_000.0), 2)
            if (abs_cutoff_ms > 0 and end_ts_ms >= abs_cutoff_ms)
            else 0.0
        )
    elif norm_window == "itd":
        if earliest_ts_ms <= 0:
            ep_c = int(_f(deploy_epoch.get("cutoff_ms")))
            if ep_c > 0:
                earliest_ts_ms = ep_c
        eff_window_hours = (
            round(max(0.0, (end_ts_ms - earliest_ts_ms) / 3_600_000.0), 2)
            if (earliest_ts_ms > 0 and end_ts_ms >= earliest_ts_ms)
            else 0.0
        )
    else:
        eff_window_hours = round(window_ms / 3_600_000.0, 2)

    top_missed = [
        e for e in window_events
        if _f(e.get("apr_pct")) > 0.0 and e.get("gate_class") != "safety"
    ][:eff_limit]

    return {
        "window": norm_window,
        "deploy_epoch": deploy_epoch,
        "window_hours": eff_window_hours,
        "breakdown_window_applied": bool(cutoff_ms > 0),
        "truncated": any_breakdown_truncated,
        "total_rejections": total_rejections,
        "window_events_count": len(window_events),
        "counts_by_strategy_reason": counts_by_strategy_reason,
        "first_hit_rejections": agg_first_hit,
        "marginal_blocking_rejections": agg_marginal,
        "gate_breakdown": agg_breakdown,
        "by_strategy": by_strategy,
        "top_rejected": top_rejected,
        "top_missed_opportunities": top_missed,
        "rejected_counterfactual_24h": {
            "items": shadow_items[:eff_limit],
            "evaluated_count": len(shadow_items),
            # Neither saved nor missed after one day, so both shares below leave them out.
            "pays_back_after_24h_count": len(shadow_items) - len(decided),
            "false_rejection_rate_pct": round((false_rej / len(decided)) * 100.0, 1) if decided else None,
            "gate_precision_pct": round((saved_cnt / len(decided)) * 100.0, 1) if decided else None,
            "saved_loss_bps": saved_loss_bps,
        },
        "safety_gate_audit_24h": build_safety_gate_audit(data_root, cutoff_ms=cutoff_ms, limit=eff_limit),
    }
