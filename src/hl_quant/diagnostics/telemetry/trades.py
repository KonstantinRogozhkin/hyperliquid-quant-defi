"""``/api/v1/trades`` and ``/api/v1/trades/{trade_id}/timeline`` payload builders.

Extracted verbatim from ``hl_quant.hl_telemetry_diagnostics`` (now a re-export facade)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hl_quant.common.io import dict_or_empty
from hl_quant.hl_diagnostics_doctor import (
    canonical_strategy_id,
    resolve_deploy_epoch,
    resolve_tier0_benchmark_apr,
    resolve_window_cutoff_ms,
    strategy_mode,
)
from hl_quant.diagnostics.telemetry._shared import (
    _STRATEGY_ALIASES,
    _STRATEGY_FOLDERS,
    _clean_str,
    _f,
    _first_opt_f,
    _fmt_utc,
    _opt_f,
    _read_json,
    make_trade_id,
)
from hl_quant.diagnostics.telemetry.open_trade_rows import position_trade_pair
from hl_quant.diagnostics.telemetry.recording import _apply_partial_trims_to_snapshots, _load_lifecycle_partial_trims
from hl_quant.diagnostics.telemetry.trade_extraction import (
    _disambiguate_trade_ids,
    _extract_strategy_trades,
    _load_counterfactual_lookup,
)


def build_trades_payload(
    data_root: Path,
    *,
    strategy: str | None = None,
    status: str = "closed",
    limit: int = 100,
    window: str = "itd",
    build_sha: str | None = None,
    built_at: str | None = None,
    epoch_id: str | None = None,
) -> dict[str, Any]:
    """Build ``GET /api/v1/trades`` payload across paper strategies."""
    norm_status = str(status or "closed").strip().lower()
    if norm_status not in {"closed", "open", "all"}:
        norm_status = "closed"
    eff_limit = 100 if limit is None else max(1, min(int(limit), 1000))

    deploy_epoch = resolve_deploy_epoch(data_root, build_sha=build_sha, built_at=built_at, epoch_id=epoch_id)
    norm_window, cutoff_ms = resolve_window_cutoff_ms(window, deploy_epoch=deploy_epoch)
    tier0_apr = resolve_tier0_benchmark_apr(data_root)
    cf_trades, _ = _load_counterfactual_lookup(data_root)

    if strategy:
        raw_s = strategy.strip().lower()
        canon = _STRATEGY_ALIASES.get(raw_s, canonical_strategy_id(raw_s))
        target_strategies = [canon] if canon in _STRATEGY_FOLDERS else []
    else:
        target_strategies = list(_STRATEGY_FOLDERS.keys())

    trades: list[dict[str, Any]] = []
    summary_by_strategy: dict[str, dict[str, Any]] = {}
    for strat in target_strategies:
        c_rows, o_rows = _extract_strategy_trades(
            data_root, strat, tier0_apr=tier0_apr, counterfactual_trades=cf_trades
        )
        if cutoff_ms > 0:
            c_rows = [r for r in c_rows if int(_f(r.get("closed_at_ms") or r.get("opened_at_ms"))) >= cutoff_ms]
        if c_rows or o_rows:
            paid_cnt = sum(1 for r in c_rows if r.get("payback_achieved"))
            premature_cnt = sum(1 for r in c_rows if (r.get("exit_diagnostics") or {}).get("premature_exit_flag"))
            summary_by_strategy[strat] = {
                "strategy_id": canonical_strategy_id(strat),
                "mode": strategy_mode(strat),
                "closed_count": len(c_rows),
                "open_count": len(o_rows),
                "payback_rate_pct": round((paid_cnt / len(c_rows)) * 100.0, 1) if c_rows else None,
                "premature_exits_count": premature_cnt,
                "avg_hold_hours": round(sum(_f(r.get("hold_hours")) for r in c_rows) / len(c_rows), 2)
                if c_rows
                else None,
                "realized_net_pnl_usd": round(sum(_f(r.get("net_pnl_usd")) for r in c_rows), 2) if c_rows else 0.0,
                "missing_net_pnl_count": sum(1 for r in c_rows if r.get("net_pnl_usd") is None),
            }
        if norm_status in {"closed", "all"}:
            trades.extend(c_rows)
        if norm_status in {"open", "all"}:
            trades.extend(o_rows)

    trades.sort(
        key=lambda r: (
            -(int(r.get("closed_at_ms") or r.get("opened_at_ms") or 0)),
            str(r.get("strategy") or ""),
            str(r.get("pair") or ""),
        )
    )
    # Count rows already disambiguated stably in _extract_strategy_trades and guard against any cross-strategy collision
    disambiguated_count = sum(1 for row in trades if row.pop("_trade_id_disambiguated", False))
    disambiguated_count += _disambiguate_trade_ids(trades)
    for row in trades:
        row.pop("_trade_id_disambiguated", None)
    return {
        "window": norm_window,
        "deploy_epoch": deploy_epoch,
        "status": norm_status,
        "strategy": strategy,
        "count": len(trades[:eff_limit]),
        "total_available": len(trades),
        "duplicate_trade_ids_disambiguated": disambiguated_count,
        "summary_by_strategy": summary_by_strategy,
        "trades": trades[:eff_limit],
    }


def _timeline_search_folders(req_id: str) -> dict[str, str]:
    """Sleeves (canonical id -> folder) that can hold ``req_id``.

    Every sleeve mints its IDs as ``make_trade_id(<its canonical id>, ...)`` (sidecars, state ring buffers and
    ledger rows alike), so a prefix naming a registered sleeve can only resolve inside that sleeve: search it alone
    instead of every sleeve's sidecars, state and ledger (a miss cost ~100 ms on a public route). Unknown or alias
    prefixes and IDs without a prefix keep the full scan.
    """
    prefix = req_id.split(":", 1)[0] if ":" in req_id else ""
    if prefix in _STRATEGY_FOLDERS:
        return {prefix: _STRATEGY_FOLDERS[prefix]}
    return dict(_STRATEGY_FOLDERS)


def build_trade_timeline_payload(data_root: Path, trade_id: str) -> dict[str, Any] | None:
    """Build ``GET /api/v1/trades/{trade_id}/timeline`` hourly black-box snapshots."""
    req_id = str(trade_id or "").strip()
    if not req_id or len(req_id) > 200 or ".." in req_id:
        return None

    # Build legacy unqualified fallback key (e.g. ``sid:pair~qual:ts`` -> ``sid:pair:ts``) for pre-qualifier sidecars;
    # keep collision-suffixed IDs (``...:ts~2``) targeting their exact disambiguated record in step 3 unless directly stored.
    has_collision_suffix = False
    tail_parts = req_id.rsplit(":", 1)
    if len(tail_parts) == 2 and "~" in tail_parts[1] and tail_parts[1].split("~", 1)[1].isdigit():
        has_collision_suffix = True
    legacy_req_id: str | None = None
    if (not has_collision_suffix) and "~" in req_id and ":" in req_id:
        parts_r = req_id.split(":")
        if len(parts_r) >= 3 and "~" in parts_r[1]:
            base_pair_r = parts_r[1].split("~", 1)[0]
            legacy_req_id = ":".join([parts_r[0], base_pair_r, *parts_r[2:]])

    search_folders = _timeline_search_folders(req_id)

    def _find_extracted_trade(strat_key: str) -> dict[str, Any] | None:
        try:
            c_tr, o_tr = _extract_strategy_trades(data_root, strat_key)
            for cand_tr in [*o_tr, *c_tr]:
                cand_tid = str(cand_tr.get("trade_id") or "")
                if cand_tid == req_id or (legacy_req_id and cand_tid == legacy_req_id):
                    return cand_tr
        except Exception:
            return None
        return None

    def _ensure_ring_buffer_open(
        raw_snaps: list[Any],
        *,
        strat_key: str,
        pos_doc: dict[str, Any] | None = None,
        matched_trade: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        out_snaps = [dict(s) for s in raw_snaps if isinstance(s, dict)]
        # Strip bogus event="open" from late snapshots (e.g. t+8.0h legacy snapshots mislabeled as open)
        for snap_i in out_snaps:
            if str(snap_i.get("event") or "").strip().lower() == "open":
                th_val = _opt_f(snap_i.get("t_plus_h"))
                if th_val is not None and th_val > 0.05:
                    snap_i.pop("event", None)

        has_valid_open = bool(
            out_snaps
            and str(out_snaps[0].get("event") or "").strip().lower() == "open"
            and ((_opt_f(out_snaps[0].get("t_plus_h")) or 0.0) <= 0.05)
        )
        if not has_valid_open:
            open_ms_syn = 0
            if isinstance(pos_doc, dict):
                open_ms_syn = int(_f(pos_doc.get("opened_ms") or pos_doc.get("settle_hour_ms") or pos_doc.get("entry_ms")))
            if open_ms_syn <= 0 and isinstance(matched_trade, dict):
                open_ms_syn = int(_f(matched_trade.get("opened_at_ms")))
            if open_ms_syn <= 0 and ":" in req_id:
                tail_tok = req_id.rsplit(":", 1)[-1].split("~", 1)[0]
                if tail_tok.isdigit():
                    ts_val = int(tail_tok)
                    open_ms_syn = ts_val * 1000 if ts_val < 10_000_000_000 else ts_val
            if open_ms_syn <= 0 and out_snaps:
                first_ts = int(_f(out_snaps[0].get("ts_ms")))
                first_th = max(0.0, _f(out_snaps[0].get("t_plus_h")))
                if first_ts > 0:
                    open_ms_syn = max(1, first_ts - int(round(first_th * 3_600_000)))
            first_s = out_snaps[0] if out_snaps else {}
            if isinstance(pos_doc, dict):
                entry_fee_syn = abs(_f(pos_doc.get("entry_cost_usd"), _f(pos_doc.get("cum_cost_usd"))))
                spot_syn = _first_opt_f(
                    pos_doc.get("spot_apr_at_entry"),
                    pos_doc.get("entry_spread_apr_pct"),
                    pos_doc.get("entry_funding_apr_pct"),
                    first_s.get("spot_1h_apr"),
                )
                ewma_syn = _first_opt_f(
                    pos_doc.get("ewma_24h_apr_at_entry"),
                    pos_doc.get("entry_ewma_apr_pct"),
                    first_s.get("ewma_24h_apr"),
                )
                fixed_syn = _first_opt_f(pos_doc.get("entry_fixed_apr_pct"), first_s.get("fixed_yu_apr"))
            else:
                entry_fee_syn = abs(_f(first_s.get("cum_fees_usd"))) * 0.5
                spot_syn = _opt_f(first_s.get("spot_1h_apr"))
                ewma_syn = _opt_f(first_s.get("ewma_24h_apr"))
                fixed_syn = _opt_f(first_s.get("fixed_yu_apr"))
                cand_tr = matched_trade if isinstance(matched_trade, dict) else _find_extracted_trade(strat_key)
                if isinstance(cand_tr, dict):
                    tr_open = int(_f(cand_tr.get("opened_at_ms")))
                    if tr_open > 0:
                        open_ms_syn = tr_open
                    cb = dict_or_empty(cand_tr.get("costs_breakdown_usd"))
                    ef_tr = abs(_f(cb.get("entry_fee")) + _f(cb.get("entry_slippage")))
                    if ef_tr > 0.0:
                        entry_fee_syn = ef_tr
                    eda_tr = dict_or_empty(cand_tr.get("entry_decision_audit"))
                    spot_syn = _first_opt_f(eda_tr.get("spot_apr_at_entry"), spot_syn)
                    ewma_syn = _first_opt_f(eda_tr.get("ewma_24h_apr_at_entry"), ewma_syn)
                    fixed_syn = _first_opt_f(cand_tr.get("entry_fixed_apr_pct"), fixed_syn)
            open_snap = {
                "t_plus_h": 0.0,
                "ts_ms": open_ms_syn if open_ms_syn > 0 else None,
                "observed_at_utc": _fmt_utc(open_ms_syn) if open_ms_syn > 0 else None,
                "spot_1h_apr": round(spot_syn, 2) if spot_syn is not None else None,
                "ewma_24h_apr": round(ewma_syn, 2) if ewma_syn is not None else None,
                "fixed_yu_apr": round(fixed_syn, 2) if fixed_syn is not None else None,
                "cum_funding_usd": 0.0,
                "cum_fees_usd": round(-abs(entry_fee_syn), 4),
                "net_pnl_usd": round(-abs(entry_fee_syn), 4),
                "event": "open",
            }
            out_snaps.insert(0, open_snap)
        return out_snaps

    def _reconcile_ring_buffer_partials(
        snaps: list[dict[str, Any]],
        *,
        strat_key: str,
        folder: str,
        pair_key: str,
        matched_trade: dict[str, Any] | None,
        status_str: str,
        already_reconciled: bool = False,
    ) -> list[dict[str, Any]]:
        if not snaps:
            return snaps
        open_ms_ref = int(_f((matched_trade or {}).get("opened_at_ms")))
        if open_ms_ref <= 0 and snaps:
            open_ms_ref = int(_f(snaps[0].get("ts_ms")))
        close_ms_ref: int | None = None
        if status_str == "closed":
            cm = int(_f((matched_trade or {}).get("closed_at_ms")))
            if cm <= 0 and snaps:
                cm = int(_f(snaps[-1].get("ts_ms")))
            close_ms_ref = cm if cm > 0 else None
        trims = _load_lifecycle_partial_trims(
            data_root / folder / "trades.parquet",
            strat_key,
            pair_key,
            open_ms=open_ms_ref,
            end_ms=close_ms_ref,
        )
        if not trims:
            return snaps
        # Detect whether persisted closed terminal snapshot ALREADY reflects the full trade PnL
        # (e.g. stat_arb_paper passes whole_net_pnl directly, or new timelines with partials_reconciled=True).
        last_snap = snaps[-1]
        exit_already_matches = bool(already_reconciled)
        if not exit_already_matches and status_str == "closed":
            if isinstance(matched_trade, dict) and matched_trade.get("net_pnl_usd") is not None:
                tr_net_v = _f(matched_trade.get("net_pnl_usd"))
                ex_net_v = _f(last_snap.get("net_pnl_usd"))
                if abs(ex_net_v - tr_net_v) <= 1e-2:
                    exit_already_matches = True
            elif strat_key == "stat_arb_paper":
                exit_already_matches = True
        if already_reconciled:
            return _apply_partial_trims_to_snapshots(
                snaps,
                [],
                matched_trade=matched_trade,
                reconcile_exit=not exit_already_matches,
            )
        return _apply_partial_trims_to_snapshots(
            snaps,
            trims,
            matched_trade=matched_trade,
            reconcile_exit=not exit_already_matches,
        )

    # 1. Check persisted closed trade timelines sidecars first
    for strat, folder in search_folders.items():
        tl_doc = _read_json(data_root / folder / "trade_timelines.json")
        if isinstance(tl_doc, dict) and isinstance(tl_doc.get("trades"), dict):
            hit = tl_doc["trades"].get(req_id)
            if hit is None and legacy_req_id:
                hit = tl_doc["trades"].get(legacy_req_id)
            if isinstance(hit, dict) and isinstance(hit.get("snapshots"), list):
                matched_tr = _find_extracted_trade(strat)
                hit_pair = str(hit.get("pair") or (matched_tr or {}).get("pair") or "")
                hit_status = str(hit.get("status") or "closed")
                snaps_out = _ensure_ring_buffer_open(
                    hit["snapshots"],
                    strat_key=strat,
                    matched_trade=matched_tr,
                )
                snaps_out = _reconcile_ring_buffer_partials(
                    snaps_out,
                    strat_key=strat,
                    folder=folder,
                    pair_key=hit_pair,
                    matched_trade=matched_tr,
                    status_str=hit_status,
                    already_reconciled=bool(hit.get("partials_reconciled")),
                )
                return {
                    "trade_id": req_id,
                    "strategy_id": canonical_strategy_id(hit.get("strategy_id") or strat),
                    "pair": hit_pair,
                    "status": hit_status,
                    "source": "ring_buffer",
                    "snapshots": snaps_out,
                }

    # 2. Check open positions' live ring buffers in state.json
    for strat, folder in search_folders.items():
        canon_sid = canonical_strategy_id(strat)
        if not req_id.startswith(f"{canon_sid}:"):
            continue  # every candidate ID below is ``make_trade_id(canon_sid, ...)``
        st = _read_json(data_root / folder / "state.json") or {}
        pos_books_tl: list[tuple[dict[str, Any] | None, str | None]] = [(st.get("positions"), None)]
        if strat == "micro_alpha_paper":
            pos_books_tl.append((st.get("settlement_positions"), "settlement_00"))
        for raw_pos, book_sleeve in pos_books_tl:
            if not isinstance(raw_pos, dict):
                continue
            for key, pos in raw_pos.items():
                if not isinstance(pos, dict):
                    continue
                pair = str(pos.get("pair") or pos.get("symbol") or pos.get("coin") or key)
                open_ms = int(_f(pos.get("opened_ms") or pos.get("settle_hour_ms") or pos.get("entry_ms")))
                tl_qual: str | None = None
                if strat == "boros_paper":
                    tl_qual = _clean_str(pos.get("market_id"), key, default="") or None
                elif strat == "micro_alpha_paper":
                    tl_qual = _clean_str(pos.get("sleeve"), book_sleeve, "h2_bounce", default="") or None
                cand_id = make_trade_id(
                    canon_sid,
                    position_trade_pair(strat, pos, pair),
                    open_ms if open_ms > 0 else None,
                    fallback_ts_ms=int(_f(st.get("last_tick_ms"))),
                    qualifier=tl_qual,
                )
                legacy_id = make_trade_id(
                    canon_sid,
                    pair,
                    open_ms if open_ms > 0 else None,
                    fallback_ts_ms=int(_f(st.get("last_tick_ms"))),
                )
                if cand_id == req_id or legacy_id == req_id:
                    snaps = pos["timeline_snapshots"] if isinstance(pos.get("timeline_snapshots"), list) else []
                    if snaps:
                        matched_tr = _find_extracted_trade(strat)
                        snaps_out = _ensure_ring_buffer_open(
                            snaps,
                            strat_key=strat,
                            pos_doc=pos,
                            matched_trade=matched_tr,
                        )
                        snaps_out = _reconcile_ring_buffer_partials(
                            snaps_out,
                            strat_key=strat,
                            folder=folder,
                            pair_key=pair,
                            matched_trade=matched_tr,
                            status_str="open",
                            already_reconciled=False,
                        )
                        return {
                            "trade_id": req_id,
                            "strategy_id": canon_sid,
                            "pair": pair,
                            "status": "open",
                            "source": "ring_buffer",
                            "snapshots": snaps_out,
                        }

    # 3. Fallback reconstruction from extracted trade record + rate_observations.json (for historical trades)
    tier0_apr = resolve_tier0_benchmark_apr(data_root)
    # rate_observations.json is ~10 MB: parse it only once a matching trade actually needs intermediate points.
    obs_cache: dict[str, dict[str, Any]] = {}

    def _obs_series() -> dict[str, Any]:
        if "series" not in obs_cache:
            obs_doc = _read_json(data_root / "hl_counterfactual" / "rate_observations.json") or {}
            obs_cache["series"] = dict_or_empty(obs_doc.get("series"))
        return obs_cache["series"]

    for strat in search_folders:
        c_rows, o_rows = _extract_strategy_trades(data_root, strat, tier0_apr=tier0_apr)
        for tr in [*o_rows, *c_rows]:
            if str(tr.get("trade_id") or "") != req_id:
                continue
            sid = str(tr.get("strategy_id") or strat)
            pair = str(tr.get("pair") or "")
            status_tr = str(tr.get("status") or "closed")
            eda = dict_or_empty(tr.get("entry_decision_audit"))
            costs_b = dict_or_empty(tr.get("costs_breakdown_usd"))
            entry_fees = abs(_f(costs_b.get("entry_fee")) + _f(costs_b.get("entry_slippage")))
            if entry_fees <= 0.0:
                entry_fees = abs(_f(tr.get("round_trip_cost_usd"))) * (0.5 if status_tr == "closed" else 1.0)
            total_fees = abs(_f(tr.get("round_trip_cost_usd"), entry_fees))
            fixed_yu = _opt_f(tr.get("entry_fixed_apr_pct"))
            open_ms = int(_f(tr.get("opened_at_ms")))
            close_ms = int(_f(tr.get("closed_at_ms")))
            hold_h = round(_f(tr.get("hold_hours")), 2)

            snapshots: list[dict[str, Any]] = [
                {
                    "t_plus_h": 0.0,
                    "ts_ms": open_ms if open_ms > 0 else None,
                    "observed_at_utc": tr.get("opened_at"),
                    "spot_1h_apr": eda.get("spot_apr_at_entry"),
                    "ewma_24h_apr": eda.get("ewma_24h_apr_at_entry"),
                    "fixed_yu_apr": fixed_yu,
                    "cum_funding_usd": 0.0,
                    "cum_fees_usd": round(-entry_fees, 4),
                    "net_pnl_usd": round(-entry_fees, 4),
                    "event": "open",
                }
            ]

            # Fill intermediate hourly points from rate_observations.json when available
            if open_ms > 0 and close_ms > open_ms + 3_600_000 and (obs_series := _obs_series()):
                pair_u = pair.upper()
                matching_ser: list[list[float]] = []
                for k_obs, pts in obs_series.items():
                    if k_obs.startswith(f"{sid}|{pair_u}") and isinstance(pts, list) and pts:
                        matching_ser = pts
                        break
                if matching_ser:
                    last_bucket = 0
                    notional_u = _f(tr.get("notional_usd"))
                    for pt in matching_ser:
                        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                            continue
                        p_ts = int(_f(pt[0]))
                        p_apr = _f(pt[1])
                        if open_ms < p_ts < close_ms:
                            h_el = round((p_ts - open_ms) / 3_600_000.0, 2)
                            h_b = int(h_el)
                            if h_b > last_bucket:
                                last_bucket = h_b
                                est_fund = round(notional_u * (p_apr / 100.0) * (h_el / 8760.0), 4) if notional_u > 0 else 0.0
                                snapshots.append(
                                    {
                                        "t_plus_h": h_el,
                                        "ts_ms": p_ts,
                                        "observed_at_utc": _fmt_utc(p_ts),
                                        "spot_1h_apr": round(p_apr, 2),
                                        "ewma_24h_apr": eda.get("ewma_24h_apr_at_entry"),
                                        "fixed_yu_apr": fixed_yu,
                                        "cum_funding_usd": est_fund,
                                        "cum_fees_usd": round(-entry_fees, 4),
                                        "net_pnl_usd": round(est_fund - entry_fees, 4),
                                    }
                                )

            if status_tr == "closed":
                ed = dict_or_empty(tr.get("exit_diagnostics"))
                raw_er = _clean_str(tr.get("exit_reason_raw"), tr.get("exit_reason"), default="closed")
                snapshots.append(
                    {
                        "t_plus_h": hold_h,
                        "ts_ms": close_ms if close_ms > 0 else None,
                        "observed_at_utc": tr.get("closed_at"),
                        "spot_1h_apr": ed["exit_spot_apr"] if ed.get("exit_spot_apr") is not None else tr.get("exit_spread_apr"),
                        "ewma_24h_apr": ed.get("exit_ewma_24h_apr"),
                        "fixed_yu_apr": fixed_yu,
                        "cum_funding_usd": round(_f(tr.get("funding_pnl_usd")), 4),
                        "cum_fees_usd": round(-total_fees, 4),
                        "net_pnl_usd": round(_f(tr.get("net_pnl_usd")), 4),
                        "event": f"exit:{raw_er}",
                    }
                )
            elif hold_h > 0.0:
                lh = dict_or_empty(tr.get("live_health"))
                st_live = _read_json(data_root / _STRATEGY_FOLDERS[strat] / "state.json") or {}
                live_ts_ms = int(_f(st_live.get("last_tick_ms") or st_live.get("observed_at_ms")))
                if live_ts_ms <= 0 or (open_ms > 0 and live_ts_ms < open_ms):
                    if open_ms > 0:
                        live_ts_ms = open_ms + int(round(hold_h * 3_600_000))
                    else:
                        live_ts_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000.0)
                snapshots.append(
                    {
                        "t_plus_h": hold_h,
                        "ts_ms": live_ts_ms,
                        "observed_at_utc": _fmt_utc(live_ts_ms),
                        "spot_1h_apr": lh.get("current_spread_spot_apr"),
                        "ewma_24h_apr": lh.get("current_spread_ewma_24h_apr"),
                        "fixed_yu_apr": fixed_yu,
                        "cum_funding_usd": round(_f(tr.get("funding_pnl_usd")), 4),
                        "cum_fees_usd": round(-entry_fees, 4),
                        "net_pnl_usd": round(_f(tr.get("net_pnl_usd")), 4),
                        "event": "live",
                    }
                )

            return {
                "trade_id": req_id,
                "strategy_id": sid,
                "pair": pair,
                "status": status_tr,
                "source": "reconstructed",
                "snapshots": snapshots,
            }

    return None
