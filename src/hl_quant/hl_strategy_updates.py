"""Strategy Detail Cards, Updates Feed, and RFC-4180 CSV Export (Neutral Trade style)."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import io
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant import hl_analytics_risk as ar

STRATEGY_MANDATES: dict[str, dict[str, Any]] = {
    "autopilot": {
        "max_leverage": "1.5x (weighted)",
        "max_dd_pct": "5.0% (global circuit breaker)",
        "venue_caps": "Tier-0 Lending >=10% · HLP <=10% · Crisis CTA <=10% · Single Sleeve <=40%",
        "redemption_window_en": "T+0 (Tier-0 + cash) / T+1h (perps) / T+4d (HLP + Boros)",
        "redemption_window_ru": "T+0 (Tier-0 + кэш) / T+1ч (перпы) / T+4д (HLP + Boros)",
        "fee_structure": "1% annual mgmt + 10% HWM perf fee (quarterly)",
    },
    "spot_perp": {
        "max_leverage": "2.0x Large / 1.5x Mid / 1.25x Small",
        "max_dd_pct": "5.0%",
        "venue_caps": "HyperCore Spot + Perp + 10% HLP + Boros Fixed Lock",
        "redemption_window_en": "T+1h (or T+4d if Boros fixed-rate locked)",
        "redemption_window_ru": "T+1ч (или T+4д при активном локе Boros)",
        "fee_structure": "1% mgmt + 20% perf",
    },
    "cross_dex": {
        "max_leverage": "2.0x per leg",
        "max_dd_pct": "5.0%",
        "venue_caps": "Hyperliquid x Lighter x Extended (L2 <=5 bps)",
        "redemption_window_en": "T+1h liquid unwind",
        "redemption_window_ru": "T+1ч ликвидное закрытие",
        "fee_structure": "1% mgmt + 20% perf",
    },
    "cex_dex_paper": {
        "max_leverage": "3.0x per leg",
        "max_dd_pct": "5.0%",
        "venue_caps": "<=25% margin per single CEX (OKX / Bybit / Binance)",
        "redemption_window_en": "T+1h multi-venue unwind",
        "redemption_window_ru": "T+1ч мультибиржевое закрытие",
        "fee_structure": "1% mgmt + 20% perf",
    },
    "stat_arb_paper": {
        "max_leverage": "2.0x per leg",
        "max_dd_pct": "5.0%",
        "venue_caps": "Zero-beta HyperCore pairs (<=4 concurrent pairs)",
        "redemption_window_en": "T+1h pair unwind",
        "redemption_window_ru": "T+1ч закрытие пар",
        "fee_structure": "1% mgmt + 20% perf",
    },
    "xsec_alpha_paper": {
        "max_leverage": "1.5x gross (2.0x hard cap)",
        "max_dd_pct": "6.0% half-lev / 12.0% halt",
        "venue_caps": "Ultra-liquid HyperCore perps (OI>=$10M, Vol>=$10M, <=1% OI/coin, BTC-beta neutral)",
        "redemption_window_en": "T+1h liquid basket unwind",
        "redemption_window_ru": "T+1ч ликвидное закрытие корзины",
        "fee_structure": "1% mgmt + 20% perf",
    },
    "xs_funding_shock_paper": {
        "max_leverage": "1.5x gross (2.0x hard cap)",
        "max_dd_pct": "8.0% half-lev / 12.0% halt",
        "venue_caps": "Liquid HyperCore LIQ30 perps (OI>=$6M, Vol>=$5M, <=1% OI/coin, hourly zero-phase EMA, BTC-beta neutral)",
        "redemption_window_en": "T+1h liquid basket unwind",
        "redemption_window_ru": "T+1ч ликвидное закрытие корзины",
        "fee_structure": "1% mgmt + 20% perf",
    },
    "xs_session_vol_paper": {
        "max_leverage": "1.5x gross (2.0x hard cap)",
        "max_dd_pct": "8.0% half-lev / 12.0% halt",
        "venue_caps": "Liquid HyperCore LIQ30 perps (50% 14d US 13-21 UTC BTC-resid + 50% 12h/168h Vol-Surge, Deribit DVOL spike guard, <=1% OI/coin, BTC-beta neutral)",
        "redemption_window_en": "T+1h liquid basket unwind",
        "redemption_window_ru": "T+1ч ликвидное закрытие корзины",
        "fee_structure": "1% mgmt + 20% perf",
    },
    "xs_clv_pressure_paper": {
        "max_leverage": "1.25x gross (2.0x hard cap)",
        "max_dd_pct": "8.0% half-lev / 12.0% halt",
        "venue_caps": "Liquid HyperCore LIQ30 perps (14d unweighted CLV rank [-1,+1], <=1% OI/coin, BTC-beta neutral)",
        "redemption_window_en": "T+1h liquid basket unwind",
        "redemption_window_ru": "T+1ч ликвидное закрытие корзины",
        "fee_structure": "1% mgmt + 20% perf",
    },
    "xs_funding_vr_paper": {
        "max_leverage": "1.5x gross (2.0x hard cap)",
        "max_dd_pct": "8.0% half-lev / 12.0% halt",
        "venue_caps": "Liquid HyperCore LIQ30 perps (50% 30d Spot-vs-Perp Funding Decoupling + 50% 14d Multi-Horizon Variance Ratio, <=1% OI/coin, BTC-beta neutral)",
        "redemption_window_en": "T+1h liquid basket unwind",
        "redemption_window_ru": "T+1ч ликвидное закрытие корзины",
        "fee_structure": "1% mgmt + 20% perf",
    },
    "listing_short_paper": {
        "max_leverage": "1.5x gross (6 slots x [10% short + 15% BTC hedge])",
        "max_dd_pct": "25.0% entry halt / +100% per-position catastrophe stop",
        "venue_caps": "New HyperCore main-dex perps with day 0-1 volume >= $20M, 30d hold, beta=1.5 BTC hedge (0% Autopilot allocation until 6+ closed paper trades)",
        "redemption_window_en": "T+1h liquid unwind (Observation)",
        "redemption_window_ru": "T+1ч ликвидное закрытие (Наблюдение)",
        "fee_structure": "1% mgmt + 20% perf",
    },
    "promoted_alpha_pool_paper": {
        "max_leverage": "1.5x gross (0.75x long + 0.75x short, BTC-beta neutral)",
        "max_dd_pct": "8.0% half-lev / 12.0% halt (per-model auto-quarantine at -6.0% DD)",
        "venue_caps": "Daily-replenished orthogonal neutral alpha pool (8-feature isolated sandbox, <=12% coin cap, <=1% OI/coin; 0% Sandbox observation until Forward Judge)",
        "redemption_window_en": "T+1h liquid basket unwind (Sandbox Pool)",
        "redemption_window_ru": "T+1ч ликвидное закрытие корзины (Пул Полигона)",
        "fee_structure": "1% mgmt + 20% perf",
    },
    "hip3_paper": {
        "max_leverage": "2.0x split-margin",
        "max_dd_pct": "5.0%",
        "venue_caps": "Clean HIP-3 cross-builder pairs (<=35 bps oracle div exit)",
        "redemption_window_en": "T+1h builder unwind",
        "redemption_window_ru": "T+1ч закрытие HIP-3",
        "fee_structure": "1% mgmt + 20% perf",
    },
    "boros_paper": {
        "max_leverage": "4.0x YU notional (25% margin lock)",
        "max_dd_pct": "5.0%",
        "venue_caps": "Pendle Boros fixed-rate YU x HyperCore / CEX perps (OI >= $100k, 24h Vol >= $10k)",
        "redemption_window_en": "T+1h liquid close (or hold to TTM maturity)",
        "redemption_window_ru": "T+1ч ликвидное закрытие (или до экспирации TTM)",
        "fee_structure": "1% mgmt + 20% perf",
    },
    "micro_alpha_paper": {
        "max_leverage": "1.5x gross (4.0x margin)",
        "max_dd_pct": "5.0%",
        "venue_caps": "HyperCore :00 funding settlement capture + H2 liquidation bounce (BTC-beta hedged)",
        "redemption_window_en": "T+1h intraday unwind",
        "redemption_window_ru": "T+1ч внутридневное закрытие",
        "fee_structure": "1% mgmt + 20% perf",
    },
    "crisis_cta": {
        "max_leverage": "1.5x gross (<=10% of Autopilot NAV)",
        "max_dd_pct": "10.0% (trailing stop + -3.0σ squeeze guard)",
        "venue_caps": "HyperCore TSMOM trend-following (BTC · ETH · SOL · HYPE · PAXG · HIP-3 RWA)",
        "redemption_window_en": "T+1h liquid perp unwind",
        "redemption_window_ru": "T+1ч ликвидное закрытие перпов",
        "fee_structure": "Internal Autopilot Sleeve (0% standalone fee)",
    },
    "metamodel": {
        "max_leverage": "2.0x",
        "max_dd_pct": "5.0% (Observation-only unless Sharpe >= 0.50)",
        "venue_caps": "Hyperliquid x CEX shadow ledger (5 bps BBO drag)",
        "redemption_window_en": "T+1h (Observation)",
        "redemption_window_ru": "T+1ч (Наблюдение)",
        "fee_structure": "1% mgmt + 20% perf",
    },
    "testnet_alo_live": {
        "max_leverage": "1.5x",
        "max_dd_pct": "5.0% kill-switch / 10.0% capital floor",
        "venue_caps": "Hyperliquid Testnet ALO post-only (hard-pinned)",
        "redemption_window_en": "T+1h Testnet flatten",
        "redemption_window_ru": "T+1ч закрытие Testnet",
        "fee_structure": "Live Testnet ALO (0% fees)",
    },
    "mm_paper_queue": {
        "max_leverage": "1.0x ($100 max inventory / coin)",
        "max_dd_pct": "5.0% (high-volatility & wide-spread circuit breakers)",
        "venue_caps": "HyperCore L2 ALO Queue (BTC · ETH · SOL · HYPE, non-adverse κ)",
        "redemption_window_en": "T+15m passive queue flatten",
        "redemption_window_ru": "T+15м закрытие котировок MM",
        "fee_structure": "Paper MM Queue (1.5 bps maker fee + calibrated adverse selection)",
    },
}

STRATEGY_ID_ALIASES: dict[str, str] = {
    "spot_perp_paper": "spot_perp",
    "cross_dex_paper": "cross_dex",
    "metamodel_paper": "metamodel",
    "mm_as_sleeve": "mm_paper_queue",
    "mm_as": "mm_paper_queue",
}

UPDATES_CANONICAL_STRATEGY_ALIASES: dict[str, str] = {
    "spot_perp": "spot_perp_paper",
    "spot_perp_hlp": "spot_perp_paper",
    "cross_dex": "cross_dex_paper",
    "cex_dex": "cex_dex_paper",
    "stat_arb": "stat_arb_paper",
    "hip3": "hip3_paper",
    "boros": "boros_paper",
    "micro_alpha": "micro_alpha_paper",
    "xsec_alpha": "xsec_alpha_paper",
    "xs_funding_shock": "xs_funding_shock_paper",
    "xs_session_vol": "xs_session_vol_paper",
    "xs_clv_pressure": "xs_clv_pressure_paper",
    "xs_funding_vr": "xs_funding_vr_paper",
    "listing_short": "listing_short_paper",
    "promoted_alpha_pool": "promoted_alpha_pool_paper",
    "metamodel_paper": "metamodel",
    "mm_as_sleeve": "mm_paper_queue",
    "mm_as": "mm_paper_queue",
    "testnet_alo": "testnet_alo_live",
    "testnet_executor": "testnet_alo_live",
    "autopilot_allocator": "autopilot",
}


def canonicalize_updates_strategy_id(strategy_id: str) -> str:
    """Normalize legacy short strategy aliases to canonical ``/api/v1/updates`` IDs."""
    key = str(strategy_id or "").strip().lower()
    return UPDATES_CANONICAL_STRATEGY_ALIASES.get(key, str(strategy_id or "").strip())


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


def _fmt_utc(ts_ms: int) -> str:
    if ts_ms <= 0:
        return ""
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def build_strategy_updates_feed(
    data_root: Path,
    *,
    strategy_id: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Aggregate chronological bilingual updates from circuit breaker, rebalances, and trades."""
    events: list[dict[str, Any]] = []

    cb = _read_json(data_root / "circuit_breaker.json")
    if isinstance(cb, dict) and cb.get("evaluated_at_ms"):
        tripped = bool(cb.get("tripped"))
        reasons = ", ".join(str(r.get("code") or "") for r in (cb.get("reasons") or []) if isinstance(r, dict))
        events.append(
            {
                "ts_ms": int(_f(cb.get("evaluated_at_ms"))),
                "observed_at_utc": str(cb.get("evaluated_at_utc") or _fmt_utc(int(_f(cb.get("evaluated_at_ms"))))),
                "strategy_id": "autopilot",
                "category": "risk",
                "title_en": f"Circuit Breaker: {'TRIPPED (' + reasons + ')' if tripped else 'Clear'}",
                "title_ru": f"Стоп-кран: {'СРАБОТАЛ (' + reasons + ')' if tripped else 'Чисто'}",
            }
        )

    rebal_p = data_root / "hl_autopilot" / "rebalances.parquet"
    if rebal_p.is_file():
        try:
            df = pd.read_parquet(rebal_p).tail(30)
            for _, r in df.iterrows():
                ts_ms = int(_f(r.get("tick_ms")))
                reason = str(r.get("reason") or "rebalance")
                turn = _f(r.get("turnover_pct"))
                events.append(
                    {
                        "ts_ms": ts_ms,
                        "observed_at_utc": str(r.get("observed_at_utc") or _fmt_utc(ts_ms)),
                        "strategy_id": "autopilot",
                        "category": "rebalance",
                        "title_en": f"Autopilot Rebalance ({reason}, turnover {turn:.1f}%)",
                        "title_ru": f"Ребаланс Автопилота ({reason}, оборот {turn:.1f}%)",
                    }
                )
        except Exception:
            pass

    trade_sources = [
        ("spot_perp_paper", data_root / "hl_spot_perp_paper" / "trades.parquet"),
        ("cross_dex_paper", data_root / "hl_cross_dex_paper" / "trades.parquet"),
        ("cex_dex_paper", data_root / "hl_cex_dex_paper" / "trades.parquet"),
        ("stat_arb_paper", data_root / "hl_stat_arb_paper" / "trades.parquet"),
        ("hip3_paper", data_root / "hl_hip3_paper" / "trades.parquet"),
        ("boros_paper", data_root / "hl_boros_paper" / "trades.parquet"),
        ("micro_alpha_paper", data_root / "hl_micro_alpha_paper" / "trades.parquet"),
        ("xsec_alpha_paper", data_root / "hl_xsec_alpha_paper" / "trades.parquet"),
        ("xs_funding_shock_paper", data_root / "hl_xs_funding_shock_paper" / "trades.parquet"),
        ("xs_session_vol_paper", data_root / "hl_xs_session_vol_paper" / "trades.parquet"),
        ("xs_clv_pressure_paper", data_root / "hl_xs_clv_pressure_paper" / "trades.parquet"),
        ("xs_funding_vr_paper", data_root / "hl_xs_funding_vr_paper" / "trades.parquet"),
        ("listing_short_paper", data_root / "hl_listing_short_paper" / "trades.parquet"),
        ("promoted_alpha_pool_paper", data_root / "hl_promoted_alpha_pool_paper" / "trades.parquet"),
    ]
    for sid, tpath in trade_sources:
        if not tpath.is_file():
            continue
        try:
            df = pd.read_parquet(tpath).tail(25)
            for _, r in df.iterrows():
                ts_ms = int(_f(r.get("tick_ms")) or _f(r.get("ts_ms")))
                act = str(r.get("action") or "TRADE")
                sym = str(
                    r.get("pair")
                    or r.get("coin")
                    or r.get("base_symbol")
                    or r.get("spot_pair")
                    or r.get("symbol")
                    or r.get("market_id")
                    or ""
                )
                rsn = str(r.get("reason") or r.get("exit_reason") or "")
                events.append(
                    {
                        "ts_ms": ts_ms,
                        "observed_at_utc": str(r.get("observed_at_utc") or _fmt_utc(ts_ms)),
                        "strategy_id": sid,
                        "category": "trade",
                        "title_en": f"{act} {sym} ({rsn})".strip() if rsn else f"{act} {sym}".strip(),
                        "title_ru": f"{act} {sym} ({rsn})".strip() if rsn else f"{act} {sym}".strip(),
                    }
                )
        except Exception:
            continue

    mm_pq = _read_json(data_root / "hl_mm_paper_queue" / "summary.json") or _read_json(
        data_root / "hl_mm_testnet" / "summary.json"
    )
    if isinstance(mm_pq, dict) and mm_pq.get("observed_at_ms"):
        mm_ts = int(_f(mm_pq.get("observed_at_ms")))
        mm_eq = _f(mm_pq.get("equity_usd"), 10_000.0)
        mm_fills = sum(
            int(_f(v.get("fills_count")))
            for v in (mm_pq.get("summaries") or {}).values()
            if isinstance(v, dict)
        )
        events.append(
            {
                "ts_ms": mm_ts,
                "observed_at_utc": str(mm_pq.get("observed_at_utc") or _fmt_utc(mm_ts)),
                "strategy_id": "mm_paper_queue",
                "category": "mm",
                "title_en": f"Paper MM Queue Tick (${mm_eq:,.2f} NAV, {mm_fills} total fills)",
                "title_ru": f"Тик Paper MM Queue (${mm_eq:,.2f} NAV, {mm_fills} сделок)",
            }
        )

    risk = _read_json(data_root / "hl_testnet_risk" / "latest.json")
    if isinstance(risk, dict) and risk.get("observed_at_ms"):
        ts_ms = int(_f(risk.get("observed_at_ms")))
        dd = _f(risk.get("drawdown_pct"))
        events.append(
            {
                "ts_ms": ts_ms,
                "observed_at_utc": str(risk.get("observed_at_utc") or _fmt_utc(ts_ms)),
                "strategy_id": "testnet_alo_live",
                "category": "regime",
                "title_en": f"Testnet Risk Probe (DD {dd:.2f}%)",
                "title_ru": f"Риск-проба Testnet (DD {dd:.2f}%)",
            }
        )

    for ev in events:
        ev["strategy_id"] = canonicalize_updates_strategy_id(str(ev.get("strategy_id") or ""))

    if strategy_id:
        canon_filter = canonicalize_updates_strategy_id(strategy_id)
        events = [e for e in events if e["strategy_id"] == canon_filter]
    events.sort(key=lambda e: -int(e.get("ts_ms") or 0))
    return events[: max(1, int(limit))]


def build_strategy_detail_payload(data_root: Path, strategy_id: str) -> dict[str, Any] | None:
    """Assemble Neutral-Trade-style detail payload for one strategy, or ``None`` if unknown."""
    strategy_id = STRATEGY_ID_ALIASES.get(strategy_id, strategy_id)
    if strategy_id not in ar.STRATEGY_NAMES:
        return None
    analytics = ar.build_desk_analytics_payload(data_root)
    summary = next((r for r in (analytics.get("leaderboard") or []) if r.get("id") == strategy_id), None)
    if summary is None:
        summary = {"id": strategy_id, "name": ar.STRATEGY_NAMES[strategy_id], "category": "Strategy"}

    curve = (analytics.get("curves") or {}).get(strategy_id) or {}
    dates = list(curve.get("dates") or [])
    gross_sp = list(curve.get("gross_shares") or curve.get("gross_share_price") or [])
    net_sp = list(curve.get("net_shares") or curve.get("net_share_price") or [])
    phase = "live" if strategy_id == "testnet_alo_live" else "paper"
    series = [
        {
            "date": d,
            "gross_share_price": gross_sp[i] if i < len(gross_sp) else None,
            "net_share_price": net_sp[i] if i < len(net_sp) else None,
            "phase": phase,
        }
        for i, d in enumerate(dates)
    ]

    state_paths = {
        "autopilot": data_root / "hl_autopilot" / "state.json",
        "spot_perp": data_root / "hl_spot_perp_paper" / "state.json",
        "cross_dex": data_root / "hl_cross_dex_paper" / "state.json",
        "cex_dex_paper": data_root / "hl_cex_dex_paper" / "state.json",
        "stat_arb_paper": data_root / "hl_stat_arb_paper" / "state.json",
        "boros_paper": data_root / "hl_boros_paper" / "state.json",
        "micro_alpha_paper": data_root / "hl_micro_alpha_paper" / "state.json",
        "crisis_cta": data_root / "hl_autopilot" / "state.json",
        "xsec_alpha_paper": data_root / "hl_xsec_alpha_paper" / "state.json",
        "xs_funding_shock_paper": data_root / "hl_xs_funding_shock_paper" / "state.json",
        "xs_session_vol_paper": data_root / "hl_xs_session_vol_paper" / "state.json",
        "xs_clv_pressure_paper": data_root / "hl_xs_clv_pressure_paper" / "state.json",
        "xs_funding_vr_paper": data_root / "hl_xs_funding_vr_paper" / "state.json",
        "listing_short_paper": data_root / "hl_listing_short_paper" / "state.json",
        "promoted_alpha_pool_paper": data_root / "hl_promoted_alpha_pool_paper" / "state.json",
        "hip3_paper": data_root / "hl_hip3_paper" / "state.json",
        "metamodel": data_root / "hl_metamodel" / "state.json",
    }
    st = _read_json(state_paths[strategy_id]) if strategy_id in state_paths else None
    positions: list[dict[str, Any]] = []
    liquidity_ladder: dict[str, Any] | None = None
    if strategy_id == "testnet_alo_live":
        risk = _read_json(data_root / "hl_testnet_risk" / "latest.json") or {}
        per_coin = risk.get("per_coin")
        if isinstance(per_coin, dict):
            positions = [dict(v, key=k) for k, v in per_coin.items() if isinstance(v, dict)]
        elif isinstance(per_coin, list):
            positions = [dict(v) for v in per_coin if isinstance(v, dict)]
    elif strategy_id == "mm_paper_queue":
        mm_st = _read_json(data_root / "hl_mm_paper_queue" / "summary.json") or _read_json(
            data_root / "hl_mm_testnet" / "summary.json"
        )
        if isinstance(mm_st, dict) and isinstance(mm_st.get("summaries"), dict):
            positions = [dict(v, key=k) for k, v in mm_st["summaries"].items() if isinstance(v, dict)]
    elif isinstance(st, dict):
        if strategy_id == "autopilot":
            positions = list(st.get("sleeves") or [])
            liquidity_ladder = (st.get("risk_telemetry") or {}).get("liquidity_ladder")
        elif strategy_id == "crisis_cta":
            cta_st = st.get("cta_state") if isinstance(st.get("cta_state"), dict) else {}
            cta_alloc = max(0.0, _f((st.get("sleeve_allocations_usd") or {}).get("crisis_cta")))
            pos_qty = cta_st.get("positions_qty") if isinstance(cta_st.get("positions_qty"), dict) else {}
            weights = cta_st.get("weights") if isinstance(cta_st.get("weights"), dict) else {}
            assets = cta_st.get("assets") if isinstance(cta_st.get("assets"), dict) else {}
            last_closes = cta_st.get("last_closes") if isinstance(cta_st.get("last_closes"), dict) else {}
            leg_opened = cta_st.get("leg_opened_ms") if isinstance(cta_st.get("leg_opened_ms"), dict) else {}
            for coin in sorted(set(pos_qty.keys()) | set(weights.keys()) | set(assets.keys())):
                qty = _f(pos_qty.get(coin), 0.0)
                a_info = assets.get(coin) if isinstance(assets.get(coin), dict) else {}
                w = _f(weights.get(coin), _f(a_info.get("weight"), 0.0))
                if abs(qty) <= 1e-12 and abs(w) <= 1e-6:
                    continue
                mark_px = _f(a_info.get("mark_px"), _f(last_closes.get(coin), _f(a_info.get("last_close"), 0.0)))
                signed_ntl = (qty * mark_px) if (abs(qty) > 1e-12 and mark_px > 0.0) else (w * cta_alloc)
                side = "long" if (qty > 0.0 or (abs(qty) <= 1e-12 and w > 0.0)) else "short"
                row_pos: dict[str, Any] = {
                    **{k: v for k, v in a_info.items() if k != "key"},
                    "key": str(coin),
                    "coin": str(coin),
                    "side": side,
                    "qty": qty,
                    "weight": round(w, 4),
                    "mark_px": mark_px,
                    "notional_usd": round(abs(signed_ntl), 2),
                    "signed_notional_usd": round(signed_ntl, 2),
                }
                if coin in leg_opened and int(_f(leg_opened.get(coin))) > 0:
                    row_pos["opened_ms"] = int(_f(leg_opened.get(coin)))
                positions.append(row_pos)
        elif strategy_id == "micro_alpha_paper":
            if isinstance(st.get("positions"), dict):
                positions.extend(dict(v, key=k) for k, v in st["positions"].items() if isinstance(v, dict))
            if isinstance(st.get("settlement_positions"), dict):
                positions.extend(
                    dict(v, key=f"{k}:settlement_00")
                    for k, v in st["settlement_positions"].items()
                    if isinstance(v, dict)
                )
        elif isinstance(st.get("positions"), dict):
            positions = [dict(v, key=k) for k, v in st["positions"].items() if isinstance(v, dict)]

    return {
        "id": strategy_id,
        "name": ar.STRATEGY_NAMES[strategy_id],
        "summary": summary,
        "mandate": STRATEGY_MANDATES.get(strategy_id, {}),
        "series": series,
        "positions": positions,
        "liquidity_ladder": liquidity_ladder,
        "updates": build_strategy_updates_feed(data_root, strategy_id=strategy_id, limit=25),
    }


def render_strategy_csv(data_root: Path, strategy_id: str) -> str | None:
    """Render RFC-4180 CSV of daily share prices and returns for a strategy."""
    detail = build_strategy_detail_payload(data_root, strategy_id)
    if detail is None:
        return None
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\r\n")
    writer.writerow(["date", "gross_share_price", "net_share_price", "gross_return_pct", "net_return_pct", "phase"])
    for row in detail["series"]:
        g_sp = row.get("gross_share_price")
        n_sp = row.get("net_share_price")
        g_ret = round((float(g_sp) - 1.0) * 100.0, 4) if isinstance(g_sp, (int, float)) else ""
        n_ret = round((float(n_sp) - 1.0) * 100.0, 4) if isinstance(n_sp, (int, float)) else ""
        writer.writerow([row.get("date", ""), g_sp if g_sp is not None else "", n_sp if n_sp is not None else "", g_ret, n_ret, row.get("phase", "paper")])
    return buf.getvalue()
