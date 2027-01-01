"""Append-only forward-paper ledger for the 30-day live validation gate (zero real orders)."""

from __future__ import annotations

from datetime import datetime, timezone
from functools import wraps
import hashlib
import html
import json
import math
from pathlib import Path
from typing import Any, Callable, Concatenate, ParamSpec

import pandas as pd

from hl_quant import paper_tracker as pt
from hl_quant.apps.nmr_hedge.backtest import compute_live_target_positions
from hl_quant.apps.nmr_hedge.config import (
    BYBIT_RISK_SPECS,
    HL_RISK_SPECS,
    MAJOR_ASSETS,
    NmrHedgeConfig,
)
from hl_quant.apps.nmr_hedge.data import FOUR_HOURS_MS, MarketPanel, fetch_live_bybit_panel
from hl_quant.apps.nmr_hedge.margin import (
    VenueAccountState,
    mark_venue_bar_4h,
    rebalance_venue_bar_4h,
    step_venue_bar_4h,
)
from hl_quant.apps.nmr_hedge.price_grid import PriceGrid
from hl_quant.apps.nmr_hedge.signals import SignalDecision
from hl_quant.common.degradation import note_degraded
from hl_quant.common.io import write_json_atomic
from hl_quant.common.state_io import exclusive_directory, read_state
from hl_quant.storage.tick_commit import recover_tick, stage_tick

_LEDGER_FILES = ("ledger.jsonl", "state.json")
_P = ParamSpec("_P")


def _account_from_dict(venue: str, default_eq: float, raw: Any) -> VenueAccountState:
    if not isinstance(raw, dict):
        return VenueAccountState(venue=venue, equity_usd=default_eq)
    return VenueAccountState(
        venue=venue,
        equity_usd=float(raw.get("equity_usd", default_eq)),
        positions_qty={str(k): float(v) for k, v in (raw.get("positions_qty") or {}).items()},
        liquidated_bars=int(raw.get("liquidated_bars", 0)),
        deleverage_events=int(raw.get("deleverage_events", 0)),
        min_equity_usd=float(raw.get("min_equity_usd", default_eq)),
        max_mmr_util_pct=float(raw.get("max_mmr_util_pct", 0.0)),
        min_headroom_usd=float(raw.get("min_headroom_usd", default_eq)),
        total_fees_usd=float(raw.get("total_fees_usd", 0.0)),
        total_funding_usd=float(raw.get("total_funding_usd", 0.0)),
        total_price_pnl_usd=float(raw.get("total_price_pnl_usd", 0.0)),
        total_earn_usd=float(raw.get("total_earn_usd", 0.0)),
        total_turnover_usd=float(raw.get("total_turnover_usd", 0.0)),
    )


def _account_to_dict(acc: VenueAccountState) -> dict[str, Any]:
    return {
        "venue": acc.venue,
        "equity_usd": acc.equity_usd,
        "positions_qty": dict(acc.positions_qty),
        "liquidated_bars": acc.liquidated_bars,
        "deleverage_events": acc.deleverage_events,
        "min_equity_usd": acc.min_equity_usd,
        "max_mmr_util_pct": acc.max_mmr_util_pct,
        "min_headroom_usd": acc.min_headroom_usd,
        "total_fees_usd": acc.total_fees_usd,
        "total_funding_usd": acc.total_funding_usd,
        "total_price_pnl_usd": acc.total_price_pnl_usd,
        "total_earn_usd": acc.total_earn_usd,
        "total_turnover_usd": acc.total_turnover_usd,
    }


def _config_fingerprint(cfg: NmrHedgeConfig) -> str:
    """Stable hash of strategy-defining settings bound to the forward-validation gate."""
    payload = {
        "nmr_total_tokens": cfg.nmr_total_tokens,
        "bybit_usdt_capital": cfg.bybit_usdt_capital,
        "hl_usdt_capital": cfg.hl_usdt_capital,
        "free_cash_earn_apr": cfg.free_cash_earn_apr,
        "fee_rt_bps": cfg.fee_rt_bps,
        "nmr_hedge_mode": cfg.nmr_hedge_mode,
        "nmr_base_hedge_ratio": cfg.nmr_base_hedge_ratio,
        "nmr_squeeze_min_ratio": cfg.nmr_squeeze_min_ratio,
        "nmr_squeeze_funding_apr_trigger": cfg.nmr_squeeze_funding_apr_trigger,
        "nmr_squeeze_ema_days": cfg.nmr_squeeze_ema_days,
        "nmr_funding_gate_min_apr_pct": cfg.nmr_funding_gate_min_apr_pct,
        "nmr_proxy_max_equity_mult": cfg.nmr_proxy_max_equity_mult,
        "nmr_proxy_rebalance_band_usd": cfg.nmr_proxy_rebalance_band_usd,
        "nmr_rebalance_band_tokens": cfg.nmr_rebalance_band_tokens,
        "bybit_min_squeeze_headroom_mult": cfg.bybit_min_squeeze_headroom_mult,
        "bybit_min_equity_floor_usd": cfg.bybit_min_equity_floor_usd,
        "bybit_max_mmr_utilization": cfg.bybit_max_mmr_utilization,
        "hl_max_mmr_utilization": cfg.hl_max_mmr_utilization,
        "bear_cta_mode": cfg.bear_cta_mode,
        "bear_cta_venue": cfg.bear_cta_venue,
        "bear_cta_max_notional_usd": cfg.bear_cta_max_notional_usd,
        "bear_cta_target_vol_usd": cfg.bear_cta_target_vol_usd,
        "bear_cta_ema_fast": cfg.bear_cta_ema_fast,
        "bear_cta_ema_slow": cfg.bear_cta_ema_slow,
        "bear_cta_ret30_thresh": cfg.bear_cta_ret30_thresh,
        "bear_cta_min_breadth": cfg.bear_cta_min_breadth,
        "bear_cta_atr_days": cfg.bear_cta_atr_days,
        "bear_cta_atr_trail_mult": cfg.bear_cta_atr_trail_mult,
    }
    # Preserve exact legacy fingerprint for existing modes so live forward-paper ledgers upgrade seamlessly.
    if cfg.nmr_hedge_mode == "funding_gated_reserve":
        payload["bybit_floor_headroom_mult"] = cfg.bybit_floor_headroom_mult
        payload["bybit_reserve_proxy_surplus_mult"] = cfg.bybit_reserve_proxy_surplus_mult
    if cfg.grid_steps > 0:
        payload |= {k: getattr(cfg, k) for k in ("grid_steps", "grid_step_log", "grid_nmr_cut", "grid_bear_cut")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _has_active_bybit_hedge(account: VenueAccountState) -> bool:
    return any(abs(float(q)) > 1e-12 for q in account.positions_qty.values())


def _is_bybit_floor_disabled(account: VenueAccountState, cfg: NmrHedgeConfig) -> bool:
    return cfg.bybit_min_equity_floor_usd > 0.0 and account.equity_usd <= cfg.bybit_min_equity_floor_usd


def _legacy_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return float(value) if math.isfinite(value) else None
    except OverflowError:
        return None


def _infer_legacy_bar_counts(
    started_ms: int,
    last_ms: int,
    cfg: NmrHedgeConfig,
    bybit: VenueAccountState,
) -> tuple[int, int, int]:
    """Only a recorded close can prove a position. A catch-up row describes its last bar alone."""
    if started_ms <= 0 or last_ms < started_ms or (last_ms - started_ms) % FOUR_HOURS_MS:
        raise ValueError("Invalid legacy NMR forward interval; restore the original checkpoint.")
    total_bars = (last_ms - started_ms) // FOUR_HOURS_MS + 1
    # The checkpoint stores actual positions (including proxy legs) for the final close.
    active = {last_ms} if _has_active_bybit_hedge(bybit) else set()
    disabled = {last_ms} if _is_bybit_floor_disabled(bybit, cfg) else set()
    ledger_path = cfg.cache_dir / "ledger.jsonl"
    if not ledger_path.is_file():
        return total_bars, len(active - disabled), len(disabled)
    with ledger_path.open(encoding="utf-8") as ledger:
        for line in ledger:
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("bar_utc"), str):
                    continue
                stamp = datetime.strptime(row["bar_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            except ValueError as exc:
                note_degraded(__name__, "infer_legacy_nmr_ledger_row", exc)
                continue
            ms = int(stamp.timestamp()) * 1000
            if not started_ms <= ms < last_ms or (ms - started_ms) % FOUR_HOURS_MS:
                continue
            equity = _legacy_number(row.get("bybit_eq_usd"))
            if equity is None:
                continue
            if cfg.bybit_min_equity_floor_usd > 0 and equity <= cfg.bybit_min_equity_floor_usd:
                disabled.add(ms)
                continue
            # Old rows did not store the proxy balance. The mode alone proves nothing.
            direct = _legacy_number(row.get("nmr_short_qty"))
            confirmed_direct = direct is not None and direct > 1e-12
            if row.get("active_hedge", confirmed_direct) is True:
                active.add(ms)
    return total_bars, len(active - disabled), len(disabled)


def _load_continuity_counts(
    state: dict[str, Any],
    last_ms: int,
    cfg: NmrHedgeConfig,
    bybit: VenueAccountState,
) -> list[int]:
    if last_ms <= 0:
        return [0, 0, 0]
    if "bars_tracked_total" in state:
        return [
            max(0, int(state.get("bars_tracked_total") or 0)),
            max(0, int(state.get("active_hedge_bars") or 0)),
            max(0, int(state.get("disabled_floor_bars") or 0)),
        ]
    return list(_infer_legacy_bar_counts(int(state.get("started_at_ms") or 0), last_ms, cfg, bybit))


def _record_continuity_bar(counts: list[int], bybit: VenueAccountState, cfg: NmrHedgeConfig) -> None:
    counts[0] += 1
    if _has_active_bybit_hedge(bybit):
        counts[1] += 1
    if _is_bybit_floor_disabled(bybit, cfg):
        counts[2] += 1


def _evaluate_forward_gate(
    days_tracked: float,
    bybit: VenueAccountState,
    hl: VenueAccountState,
    cfg: NmrHedgeConfig,
    counts: list[int],
) -> tuple[float, bool]:
    total_bars, active_bars, disabled_bars = counts
    active_pct = round((active_bars / float(total_bars)) * 100.0, 2) if total_bars > 0 else 0.0
    min_active_pct = 80.0 if cfg.nmr_hedge_mode != "none" else 0.0
    ready = bool(
        days_tracked >= cfg.forward_gate_days
        and bybit.liquidated_bars == 0
        and hl.liquidated_bars == 0
        and bybit.deleverage_events == 0
        and hl.deleverage_events == 0
        and not _is_bybit_floor_disabled(bybit, cfg)
        and disabled_bars == 0
        and total_bars > 0
        and active_bars * 100 >= min_active_pct * total_bars
    )
    return active_pct, ready


def _dispatch_paper_alerts(
    prev_state: dict[str, Any] | None,
    new_state: dict[str, Any],
    collected_alerts: list[str],
    cfg: NmrHedgeConfig,
    *,
    bars_processed: int,
    notify: bool,
    alert_sender: Callable[[str], None] | None,
) -> tuple[list[str], bool]:
    if bars_processed <= 0:
        return [], False
    alerts = list(collected_alerts) if collected_alerts else detect_paper_alerts(prev_state, new_state, cfg)
    if not (notify and alerts):
        return alerts, False
    rich_html = format_nmr_hedge_alert_html(new_state, alerts)
    try:
        if alert_sender is not None:
            alert_sender(rich_html)
            return alerts, True
        token, chat_id, thread_id = pt.load_telegram_credentials((Path.cwd() / ".env",))
        if token and chat_id:
            pt.send_telegram_rich_message(
                rich_html,
                bot_token=token,
                chat_id=chat_id,
                thread_id=thread_id,
                humanize=False,
            )
            return alerts, True
    except Exception as exc:  # noqa: BLE001
        note_degraded(__name__, "nmr_hedge_telegram_alert", exc)
    return alerts, False


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    """Write a new file: in a staged tick the old one is a hard link to the published journal."""
    published = path.read_text(encoding="utf-8") if path.is_file() else ""
    path.unlink(missing_ok=True)
    path.write_text(published + json.dumps(row, sort_keys=True) + "\n", encoding="utf-8")


def _read_checkpoint(cache_dir: Path) -> dict[str, Any] | None:
    """The saved book, ``None`` before the first tick. A broken or lost one raises instead of restarting the gate."""
    cause: ValueError | None = None
    try:
        state = read_state(cache_dir / "state.json")
        if state is None and not (cache_dir / "ledger.jsonl").is_file():
            return None
    except ValueError as exc:  # truncated or empty file
        state, cause = None, exc
    if state is not None and state.get("last_bar_ms") and all(_has_equity(state.get(v)) for v in ("bybit", "hyperliquid")):
        return state
    raise ValueError(
        f"Missing or invalid checkpoint of an existing forward-paper ledger in {cache_dir}: restore state.json, "
        "or move the whole directory away to restart the validation gate."
    ) from cause


def _has_equity(account: Any) -> bool:
    """An account without its equity would silently start over with the default capital."""
    return isinstance(account, dict) and isinstance(account.get("equity_usd"), (int, float))


def _serialized(
    run: Callable[Concatenate[NmrHedgeConfig, _P], dict[str, Any]],
) -> Callable[Concatenate[NmrHedgeConfig, _P], dict[str, Any]]:
    """One tick at a time. A tick decided before a crash is published before the next one reads the book."""

    @wraps(run)
    def locked(cfg: NmrHedgeConfig, *args: _P.args, **kwargs: _P.kwargs) -> dict[str, Any]:
        with exclusive_directory(cfg.cache_dir):
            recover_tick(cfg.cache_dir, _LEDGER_FILES)
            return run(cfg, *args, **kwargs)

    return locked


def detect_paper_alerts(
    prev_state: dict[str, Any] | None,
    new_state: dict[str, Any],
    cfg: NmrHedgeConfig,
) -> list[str]:
    """Return concise alert reasons ONLY on material regime, funding, floor, or risk transitions."""
    reasons: list[str] = []
    prev_d = (prev_state or {}).get("last_decision")
    new_d = new_state.get("last_decision")
    if not isinstance(new_d, dict):
        return reasons
    prev_d_map: dict[str, Any] = prev_d if isinstance(prev_d, dict) else {}

    if prev_d_map:
        prev_proxy = bool(prev_d_map.get("nmr_proxy_active", False))
        new_proxy = bool(new_d.get("nmr_proxy_active", False))
        if prev_proxy != new_proxy:
            label = "прокси BTC/ETH/SOL (фандинг NMR < 0%)" if new_proxy else "прямой шорт NMRUSDT"
            reasons.append(f"Смена режима Layer 1: {label}")
        else:
            prev_q = float(prev_d_map.get("nmr_target_short_qty") or 0.0)
            new_q = float(new_d.get("nmr_target_short_qty") or 0.0)
            crossed_zero = (prev_q == 0.0) != (new_q == 0.0)
            if crossed_zero or abs(new_q - prev_q) >= max(cfg.nmr_rebalance_band_tokens, 1e-6):
                reasons.append(f"Изменение цели шорта NMR: {prev_q:.1f} → {new_q:.1f} NMR")

        prev_bear = str(prev_d_map.get("bear_regime") or "")
        new_bear = str(new_d.get("bear_regime") or "")
        if prev_bear and new_bear and prev_bear != new_bear:
            reasons.append(f"Смена режима Bear CTA: {prev_bear} → {new_bear}")

    new_f = float(new_d.get("nmr_funding_24h_apr_pct") or 0.0)
    prev_f = float(prev_d_map.get("nmr_funding_24h_apr_pct") or 0.0) if prev_d_map else 0.0
    if new_f < -20.0 and (not prev_d_map or prev_f >= -20.0):
        reasons.append(f"Фандинг NMR упал ниже -20% APR: {new_f:+.1f}%")

    prev_bb_raw = (prev_state or {}).get("bybit")
    prev_bb: dict[str, Any] = prev_bb_raw if isinstance(prev_bb_raw, dict) else {}
    new_bb_raw = new_state.get("bybit")
    new_bb: dict[str, Any] = new_bb_raw if isinstance(new_bb_raw, dict) else {}
    prev_hl_raw = (prev_state or {}).get("hyperliquid")
    prev_hl: dict[str, Any] = prev_hl_raw if isinstance(prev_hl_raw, dict) else {}
    new_hl_raw = new_state.get("hyperliquid")
    new_hl: dict[str, Any] = new_hl_raw if isinstance(new_hl_raw, dict) else {}

    warn_floor = cfg.bybit_min_equity_floor_usd + 150.0
    new_eq = float(new_bb.get("equity_usd") or cfg.bybit_usdt_capital)
    prev_eq = float(prev_bb.get("equity_usd") or cfg.bybit_usdt_capital) if prev_bb else new_eq + 100.0
    if cfg.bybit_min_equity_floor_usd > 0.0 and new_eq <= cfg.bybit_min_equity_floor_usd:
        if not prev_bb or prev_eq > cfg.bybit_min_equity_floor_usd:
            reasons.append(
                f"Хедж Bybit отключён: баланс достиг стоп-пола ${cfg.bybit_min_equity_floor_usd:.0f} (${new_eq:.0f})"
            )
    elif cfg.bybit_min_equity_floor_usd > 0.0 and new_eq <= warn_floor:
        if not prev_bb or prev_eq > warn_floor or (prev_eq - new_eq) >= 50.0:
            reasons.append(
                f"Баланс Bybit близко к стоп-полу ${cfg.bybit_min_equity_floor_usd:.0f}: ${new_eq:.0f}"
            )

    for venue_label, p_acc, n_acc in (("Bybit", prev_bb, new_bb), ("Hyperliquid", prev_hl, new_hl)):
        if int(n_acc.get("liquidated_bars") or 0) > int(p_acc.get("liquidated_bars") or 0):
            reasons.append(f"Ликвидация на {venue_label}!")
        if int(n_acc.get("deleverage_events") or 0) > int(p_acc.get("deleverage_events") or 0):
            reasons.append(f"Сработало снижение риска / стоп на {venue_label}")

    return reasons


def format_nmr_hedge_alert_html(new_state: dict[str, Any], reasons: list[str]) -> str:
    """Format a concise Russian Telegram Rich HTML alert for Counter-NMR paper-tick events."""
    dec_raw = new_state.get("last_decision")
    dec: dict[str, Any] = dec_raw if isinstance(dec_raw, dict) else {}
    bb_raw = new_state.get("bybit")
    bb: dict[str, Any] = bb_raw if isinstance(bb_raw, dict) else {}
    hl_raw = new_state.get("hyperliquid")
    hl: dict[str, Any] = hl_raw if isinstance(hl_raw, dict) else {}
    items = "".join(f"<li>{html.escape(r)}</li>" for r in reasons)
    nmr_q = float(dec.get("nmr_target_short_qty") or 0.0)
    nmr_f = float(dec.get("nmr_funding_24h_apr_pct") or 0.0)
    proxy_flag = "да" if dec.get("nmr_proxy_active") else "нет"
    bear_reg = str(dec.get("bear_regime") or "OFF")
    bar_utc = str(new_state.get("last_bar_utc") or "")
    book = "Counter-NMR V3" if dec.get("nmr_hedge_mode") == "funding_gated_reserve" else "Counter-NMR"
    book += " Grid" if new_state.get("grid") else ""
    return (
        f"<h1>🛡 {book} Paper Alert</h1>"
        f"<ul>{items}</ul>"
        f"<p><b>Бар:</b> <code>{html.escape(bar_utc)}</code> · "
        f"<b>Дней:</b> {float(new_state.get('days_tracked') or 0.0):.1f}/{int(new_state.get('forward_gate_days') or 30)}<br>"
        f"<b>Bybit:</b> ${float(bb.get('equity_usd') or 0.0):.0f} · "
        f"<b>HL:</b> ${float(hl.get('equity_usd') or 0.0):.0f} · "
        f"<b>NMR f24:</b> {nmr_f:+.1f}% APR<br>"
        f"<b>Цель NMR:</b> -{nmr_q:.1f} · <b>Прокси:</b> {proxy_flag} · <b>Bear CTA:</b> {html.escape(bear_reg)}</p>"
        "<footer>Read-only forward-paper (реальные ордера отключены)</footer>"
    )


def _decide(
    panel: MarketPanel,
    cfg: NmrHedgeConfig,
    bybit: VenueAccountState,
    hl: VenueAccountState,
    grid: PriceGrid,
    *,
    new_bar: dict[str, float] | None = None,
) -> SignalDecision:
    """Targets at the last close of ``panel`` for the book as it stands. ``new_bar``: that close, when the grid has not seen it."""
    decision = compute_live_target_positions(
        panel,
        cfg,
        bybit_equity_usd=bybit.equity_usd,
        hl_equity_usd=hl.equity_usd,
        current_nmr_short_qty=abs(bybit.positions_qty.get("NMR", 0.0)),
    )
    return grid.apply(decision, bybit.equity_usd) if new_bar is None else grid.step(new_bar, decision, bybit.equity_usd)


@_serialized
def run_paper_tick(
    cfg: NmrHedgeConfig,
    *,
    panel: MarketPanel | None = None,
    notify: bool = False,
    alert_sender: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Advance the isolated forward-paper ledger by any newly closed 4h Bybit bars."""
    # 450d warmup (2700 4h bars = 4.5x EMA100 span) keeps initial-seed weight < 0.012%.
    live_panel = panel or fetch_live_bybit_panel(lookback_days=450)
    idx = live_panel.close_4h.index
    if len(idx) < 2:
        raise ValueError("Live panel must have at least 2 closed 4h bars")

    prev_state = _read_checkpoint(cfg.cache_dir)
    state: dict[str, Any] = dict(prev_state) if prev_state is not None else {}
    cfg_fp = _config_fingerprint(cfg)
    existing_fp = state.get("config_fingerprint")
    if isinstance(existing_fp, str) and existing_fp and existing_fp != cfg_fp:
        raise ValueError(
            f"Forward-paper ledger config mismatch (stored={existing_fp}, current={cfg_fp}); "
            "use a separate cache_dir or reset the ledger to restart the 30-day gate."
        )

    bybit = _account_from_dict("bybit", cfg.bybit_usdt_capital, state.get("bybit"))
    hl = _account_from_dict("hyperliquid", cfg.hl_usdt_capital, state.get("hyperliquid"))
    bybit_usd_bands = (
        {c: cfg.nmr_proxy_rebalance_band_usd for c in MAJOR_ASSETS}
        if cfg.nmr_hedge_mode in ("funding_gated_proxy", "funding_gated_reserve")
        else None
    )
    last_ms = int(state.get("last_bar_ms") or 0)
    started_at_ms = int(state.get("started_at_ms") or 0)
    continuity = _load_continuity_counts(state, last_ms, cfg, bybit)
    grid = PriceGrid.from_checkpoint(cfg, state)
    bars_processed = 0
    collected_alerts: list[str] = []
    running_prev_state: dict[str, Any] | None = prev_state

    latest_ts = idx[-1]
    latest_ms = int(latest_ts.timestamp() * 1000)

    if last_ms <= 0:
        # First tick initializes the paper position at the latest closed bar close.
        started_at_ms = latest_ms
        px = {str(c): float(live_panel.close_4h[c].iloc[-1]) for c in live_panel.close_4h.columns}
        decision = _decide(live_panel, cfg, bybit, hl, grid, new_bar=px)
        step_venue_bar_4h(
            bybit, px, px, px, px, {c: 0.0 for c in px},
            decision.bybit_target_signed_qty(cfg.bear_cta_venue),
            BYBIT_RISK_SPECS,
            fee_rt_bps=cfg.fee_rt_bps,
            max_mmr_util=cfg.bybit_max_mmr_utilization,
            free_cash_earn_apr=0.0,
            rebalance_band_qty={"NMR": cfg.nmr_rebalance_band_tokens},
            rebalance_band_notional_usd=bybit_usd_bands,
            min_equity_floor_usd=cfg.bybit_min_equity_floor_usd,
        )
        step_venue_bar_4h(
            hl, px, px, px, px, {c: 0.0 for c in MAJOR_ASSETS},
            decision.hl_target_signed_qty(cfg.bear_cta_venue),
            HL_RISK_SPECS,
            fee_rt_bps=cfg.fee_rt_bps,
            max_mmr_util=cfg.hl_max_mmr_utilization,
            free_cash_earn_apr=0.0,
        )
        bars_processed = 1
        _record_continuity_bar(continuity, bybit, cfg)
    else:
        idx_ms = ((pd.DatetimeIndex(idx) - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1ms")).to_numpy(dtype="int64")
        if last_ms < int(idx_ms[0]):
            raise ValueError(
                f"Forward-paper ledger gap: saved last_bar_ms={last_ms} precedes panel start {int(idx_ms[0])}; "
                "cannot guarantee continuous PnL/liquidation accounting — fetch wider history or restart validation."
            )
        if latest_ms < last_ms:
            raise ValueError(
                f"Forward-paper ledger stale panel: saved last_bar_ms={last_ms} exceeds panel end {latest_ms}; "
                "refusing to rewind checkpoint."
            )
        if last_ms not in {int(v) for v in idx_ms.tolist()}:
            raise ValueError(
                f"Forward-paper ledger missing checkpoint candle: saved last_bar_ms={last_ms} not found in panel; "
                "refusing to replay without exact previous close."
            )
        new_mask = idx_ms > last_ms
        new_positions = [i for i, flag in enumerate(new_mask) if flag]
        prev_expected = last_ms
        for pos in new_positions:
            cur_ms = int(idx_ms[pos])
            if cur_ms - prev_expected != FOUR_HOURS_MS:
                raise ValueError(
                    f"Forward-paper ledger internal gap: expected {prev_expected + FOUR_HOURS_MS}, got {cur_ms}; "
                    "cannot advance validation gate across missing 4h bars."
                )
            prev_expected = cur_ms
        hl_fund_aligned = (
            live_panel.hl_funding_4h.reindex(idx).reindex(columns=list(MAJOR_ASSETS)).astype(float)
            if live_panel.hl_funding_4h is not None
            else None
        )
        decision = _decide(live_panel, cfg, bybit, hl, grid)
        for pos in new_positions:
            prev_i = max(0, pos - 1)
            prev_c = {str(c): float(live_panel.close_4h[c].iloc[prev_i]) for c in live_panel.close_4h.columns}
            b_hi = {str(c): float(live_panel.high_4h[c].iloc[pos]) for c in live_panel.close_4h.columns}
            b_lo = {str(c): float(live_panel.low_4h[c].iloc[pos]) for c in live_panel.close_4h.columns}
            b_cl = {str(c): float(live_panel.close_4h[c].iloc[pos]) for c in live_panel.close_4h.columns}
            b_fn = {str(c): float(live_panel.funding_4h[c].iloc[pos]) for c in live_panel.close_4h.columns}
            if hl_fund_aligned is not None:
                b_hl_fn = {
                    c: (
                        float(hl_fund_aligned[c].iloc[pos])
                        if pd.notna(hl_fund_aligned[c].iloc[pos])
                        else b_fn[c]
                    )
                    for c in MAJOR_ASSETS
                }
            else:
                b_hl_fn = {c: b_fn[c] for c in MAJOR_ASSETS}
            sub_panel = MarketPanel(
                dataset_name=live_panel.dataset_name,
                open_4h=live_panel.open_4h.iloc[: pos + 1],
                high_4h=live_panel.high_4h.iloc[: pos + 1],
                low_4h=live_panel.low_4h.iloc[: pos + 1],
                close_4h=live_panel.close_4h.iloc[: pos + 1],
                funding_4h=live_panel.funding_4h.iloc[: pos + 1],
                notes=live_panel.notes,
                hl_funding_4h=(hl_fund_aligned.iloc[: pos + 1] if hl_fund_aligned is not None else None),
            )
            # Mark bar FIRST so target sizing uses post-mark equity.
            mark_bb = mark_venue_bar_4h(
                bybit, prev_c, b_hi, b_lo, b_cl, b_fn,
                BYBIT_RISK_SPECS,
                fee_rt_bps=cfg.fee_rt_bps,
                max_mmr_util=cfg.bybit_max_mmr_utilization,
                free_cash_earn_apr=cfg.free_cash_earn_apr,
                min_equity_floor_usd=cfg.bybit_min_equity_floor_usd,
            )
            mark_hl = mark_venue_bar_4h(
                hl, prev_c, b_hi, b_lo, b_cl, b_hl_fn,
                HL_RISK_SPECS,
                fee_rt_bps=cfg.fee_rt_bps,
                max_mmr_util=cfg.hl_max_mmr_utilization,
                free_cash_earn_apr=cfg.free_cash_earn_apr,
                conservative_intrabar_funding=True,
            )
            decision = _decide(sub_panel, cfg, bybit, hl, grid, new_bar=b_cl)
            rebalance_venue_bar_4h(
                bybit, b_cl,
                decision.bybit_target_signed_qty(cfg.bear_cta_venue),
                BYBIT_RISK_SPECS,
                fee_rt_bps=cfg.fee_rt_bps,
                rebalance_band_qty={"NMR": cfg.nmr_rebalance_band_tokens},
                rebalance_band_notional_usd=bybit_usd_bands,
                skip_rebalance=(mark_bb.liquidated or mark_bb.deleveraged),
            )
            rebalance_venue_bar_4h(
                hl, b_cl,
                decision.hl_target_signed_qty(cfg.bear_cta_venue),
                HL_RISK_SPECS,
                fee_rt_bps=cfg.fee_rt_bps,
                skip_rebalance=(mark_hl.liquidated or mark_hl.deleveraged),
            )
            step_state: dict[str, Any] = {
                "bybit": _account_to_dict(bybit),
                "hyperliquid": _account_to_dict(hl),
                "last_decision": decision.to_dict(),
            }
            for reason in detect_paper_alerts(running_prev_state, step_state, cfg):
                if reason not in collected_alerts:
                    collected_alerts.append(reason)
            running_prev_state = step_state
            bars_processed += 1
            _record_continuity_bar(continuity, bybit, cfg)

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    days_tracked = max(0.0, (latest_ms - started_at_ms) / 86_400_000.0) if started_at_ms > 0 else 0.0
    nmr_eq_usd = cfg.nmr_total_tokens * float(live_panel.close_4h["NMR"].iloc[-1])
    active_hedge_pct, gate_ready = _evaluate_forward_gate(days_tracked, bybit, hl, cfg, continuity)
    new_state: dict[str, Any] = {
        "updated_at_utc": now_utc,
        "config_fingerprint": cfg_fp,
        "started_at_ms": started_at_ms,
        "last_bar_ms": latest_ms,
        "last_bar_utc": latest_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "days_tracked": round(days_tracked, 2),
        "forward_gate_days": cfg.forward_gate_days,
        "bars_tracked_total": continuity[0],
        "active_hedge_bars": continuity[1],
        "active_hedge_pct": active_hedge_pct,
        "disabled_floor_bars": continuity[2],
        "gate_ready": gate_ready,
        "nmr_total_tokens": cfg.nmr_total_tokens,
        "nmr_eq_usd": round(nmr_eq_usd, 2),
        "bybit": _account_to_dict(bybit),
        "hyperliquid": _account_to_dict(hl),
        "last_decision": decision.to_dict(),
        **grid.to_state(),
    }
    with stage_tick(cfg.cache_dir, _LEDGER_FILES) as stage:
        if bars_processed > 0:
            _append_jsonl(
                stage / "ledger.jsonl",
                {
                    "tick_utc": now_utc,
                    "bar_utc": new_state["last_bar_utc"],
                    "bars_processed": bars_processed,
                    "nmr_eq_usd": round(nmr_eq_usd, 2),
                    "bybit_eq_usd": round(bybit.equity_usd, 2),
                    "hl_eq_usd": round(hl.equity_usd, 2),
                    "nmr_short_qty": abs(bybit.positions_qty.get("NMR", 0.0)),
                    "active_hedge": _has_active_bybit_hedge(bybit),
                    "bybit_max_mmr_util_pct": round(bybit.max_mmr_util_pct, 2),
                    "liquidated_bars_total": bybit.liquidated_bars + hl.liquidated_bars,
                },
            )
        write_json_atomic(stage / "state.json", new_state)
    alerts_triggered, alert_sent = _dispatch_paper_alerts(
        prev_state,
        new_state,
        collected_alerts,
        cfg,
        bars_processed=bars_processed,
        notify=notify,
        alert_sender=alert_sender,
    )
    return {
        "bars_processed": bars_processed,
        "alerts_triggered": alerts_triggered,
        "alert_sent": alert_sent,
        **new_state,
    }


def load_paper_status(cfg: NmrHedgeConfig) -> dict[str, Any]:
    """Read-only status of the isolated Counter-NMR forward-paper ledger."""
    state = _read_checkpoint(cfg.cache_dir)
    if state is None:
        return {
            "initialized": False,
            "cache_dir": str(cfg.cache_dir),
            "days_tracked": 0.0,
            "forward_gate_days": cfg.forward_gate_days,
            "gate_ready": False,
        }
    return {
        "initialized": True,
        "cache_dir": str(cfg.cache_dir),
        **state,
    }
