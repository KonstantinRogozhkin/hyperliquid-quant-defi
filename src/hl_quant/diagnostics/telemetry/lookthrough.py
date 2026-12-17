"""Look-through exposure, venue and sleeve-level helpers shared by attribution and stress payloads.

Extracted verbatim from ``hl_quant.hl_telemetry_diagnostics`` (now a re-export facade)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.common.frames import string_records
from hl_quant.portfolio.carry_forecast import projected_spread_apr
from hl_quant.common.io import dict_or_empty
from hl_quant.analytics.lookthrough import extract_sleeve_cash_and_sweep
from hl_quant.common.parquet import read_parquet_cached as _read_parquet_cached
from hl_quant.hl_portfolio_dashboard import normalize_autopilot_state
from hl_quant.diagnostics.telemetry._shared import _STRATEGY_FOLDERS, _f, _opt_f, _read_json, _row_ts_ms
from hl_quant.domain.strategy_registry import carry_stress_ids, dispersion_stress_ids, xsec_engine_ids
from hl_quant.common.portfolio_store import portfolio_store


# Derived from the strategy registry ``engine`` (carry + fixed-rate; xsec + pairs + listing).
_CARRY_STRESS_SLEEVES: tuple[str, ...] = carry_stress_ids()

CARRY_EXCESS_ROE_SLEEVES: tuple[str, ...] = carry_stress_ids()

_DISPERSION_STRESS_SLEEVES: tuple[str, ...] = dispersion_stress_ids()
_XSEC_ENGINE_SLEEVES: frozenset[str] = frozenset(xsec_engine_ids())

_CEX_VENUE_CAP_WEIGHTS: dict[str, float] = {
    "binance": 0.25,
    "okx": 0.25,
    "bybit": 0.25,
    "bitget": 0.25,
    "gate": 0.25,
    "kucoin": 0.25,
    "deribit_usdc": 0.25,
    "phemex": 0.20,
    "mexc": 0.15,
    "kraken_futures": 0.15,
    "kraken": 0.15,
}

_EXTERNAL_DEX_VENUES: frozenset[str] = frozenset(
    {
        "lighter",
        "variational",
        "paradex",
        "edgex",
        "extended",
        "ethereal",
        "pacifica",
        "ostium",
        "vest",
        "aster",
        "grvt",
        "drift",
        "dydx",
        "gmx",
        "aevo",
        "bybit",
        "binance",
        "okx",
        "bitget",
        "gate",
        "kucoin",
        "coinbase",
        "kraken",
        "mexc",
    }
)

_HL_INTERNAL_DEX_NAMES: frozenset[str] = frozenset(
    {"", "hl", "hyperliquid", "core", "hl_core", "main", "xyz", "flx", "km", "hyna", "vntl", "cash", "io", "para"}
)

_NON_CRYPTO_SYMBOLS: frozenset[str] = frozenset(
    {
        # Precious & industrial metals
        "PAXG", "XAU", "XAUT", "GOLD", "XAG", "SILVER", "PLATINUM", "XPT",
        "PALLADIUM", "XPD", "COPPER", "HG", "ALUMINUM", "NICKEL",
        # Energy & commodities
        "CL", "WTI", "CRUDE", "OIL", "BRENTOIL", "BRENT", "NATGAS", "NG",
        "USOIL", "UKOIL", "WHEAT", "CORN", "SOYBEAN",
        # FX
        "EUR", "JPY", "GBP", "CHF", "AUD", "CAD", "NZD", "CNY", "CNH",
        "KRW", "MXN", "SGD", "HKD", "INR", "BRL", "TRY", "ZAR", "SEK", "NOK",
        "DXY", "USDJPY", "EURUSD", "GBPUSD", "USDCHF", "AUDUSD", "USDCAD",
        # Indices & rates
        "SP500", "SPX", "SPY", "ES", "XYZ100", "NDX", "QQQ", "NAS100", "NQ",
        "DJI", "DOW", "US30", "RUT", "IWM", "VIX", "DAX", "FTSE", "NIKKEI",
        "TLT", "US10Y", "US2Y", "US30Y", "ZB", "ZN",
        # TradFi equities / ETFs
        "NVDA", "TSLA", "AAPL", "MSFT", "AMZN", "GOOGL", "GOOG", "META",
        "COIN", "MSTR", "HOOD", "PLTR", "AMD", "INTC", "NFLX", "ORCL",
        "CRCL", "ARM", "AVGO", "MU", "SMCI", "BABA", "GME", "AMC",
        "GLD", "SLV", "USO", "EWY", "EWZ", "FXI", "HYG",
        # Stablecoins
        "USDC", "USDT", "USDT0", "DAI", "USDE", "USDS", "FDUSD", "USDH",
    }
)


def _is_non_crypto_symbol(raw_symbol: str) -> bool:
    """Return True for TradFi / FX / Commodities / Metals / Equities / Stablecoin tickers."""
    s = str(raw_symbol or "").strip().upper()
    if not s:
        return False
    if ":" in s:
        prefix, base = s.split(":", 1)
        if prefix in {"XYZ", "KM", "FLX", "CASH", "VNTL"}:
            return True
        s = base.strip()
    for sep in ("-", "/"):
        if sep in s:
            s = s.split(sep, 1)[0].strip()
    return s in _NON_CRYPTO_SYMBOLS


def _autopilot_allocation_map(ap: dict[str, Any] | None) -> dict[str, float]:
    """Extract non-negative Autopilot per-sleeve USD allocations from normalized state."""
    if not isinstance(ap, dict):
        return {}
    out: dict[str, float] = {}
    raw_alloc = ap.get("sleeve_allocations_usd")
    if isinstance(raw_alloc, dict):
        for k, v in raw_alloc.items():
            out[str(k)] = max(0.0, _f(v))
    for s in ap.get("sleeves") or []:
        if isinstance(s, dict) and s.get("name"):
            sname = str(s["name"])
            if sname not in out:
                out[sname] = max(0.0, _f(s.get("allocation_usd")))
    return out


def _compute_sleeve_locked_usd(sname: str, s_doc: dict[str, Any]) -> float:
    """Unified locked-capital / margin calculator used consistently across lookthrough, idle cash & headroom."""
    if not isinstance(s_doc, dict):
        return 0.0
    pos_vals: list[dict[str, Any]] = []
    if isinstance(s_doc.get("positions"), dict):
        pos_vals.extend(p for p in s_doc["positions"].values() if isinstance(p, dict))
    if sname == "micro_alpha_paper" and isinstance(s_doc.get("settlement_positions"), dict):
        pos_vals.extend(p for p in s_doc["settlement_positions"].values() if isinstance(p, dict))

    agg_locked = max(0.0, _f(s_doc.get("margin_locked_usd"), _f(s_doc.get("collateral_used_usd"))))

    if sname == "spot_perp_paper":
        pos_locked = 0.0
        for p in pos_vals:
            spot_l = max(0.0, _f(p.get("spot_notional_usd")))
            perp_l = max(0.0, _f(p.get("margin_locked_usd"), _f(p.get("perp_margin_usd"))))
            boros_l = max(0.0, _f(p.get("boros_margin_usd")))
            pos_locked += spot_l + perp_l + boros_l
        return pos_locked if pos_locked > 0.0 else agg_locked

    if sname == "boros_paper":
        pos_locked = 0.0
        for p in pos_vals:
            pm = max(
                0.0,
                _f(
                    p.get("collateral_posted_usd"),
                    _f(p.get("boros_margin_usd"), _f(p.get("margin_locked_usd"))),
                ),
            )
            pos_locked += pm
        if pos_locked > 0.0:
            return pos_locked
        return max(0.0, _f(s_doc.get("collateral_used_usd"), _f(s_doc.get("margin_locked_usd"))))

    if sname == "listing_short_paper":
        if agg_locked > 0.0:
            return agg_locked
        pos_locked = 0.0
        for p in pos_vals:
            pm = max(0.0, _f(p.get("margin_locked_usd")))
            if pm <= 0.0:
                coin_ntl = abs(_f(p.get("notional_usd")))
                btc_px = _f(p.get("last_btc_px"), _f(p.get("btc_entry_px")))
                btc_ntl = abs(_f(p.get("btc_size")) * btc_px) if btc_px > 0.0 else 0.0
                pm = (coin_ntl + btc_ntl) / 3.0
            pos_locked += pm
        if pos_locked > 0.0:
            return pos_locked
        gross_n = max(0.0, _f(s_doc.get("gross_notional_usd")))
        return gross_n / 3.0 if gross_n > 0.0 else 0.0

    pos_locked = 0.0
    for p in pos_vals:
        pm = max(0.0, _f(p.get("margin_locked_usd"), _f(p.get("collateral_posted_usd"))))
        if pm <= 0.0:
            pm = (
                max(0.0, _f(p.get("spot_notional_usd")))
                + max(0.0, _f(p.get("perp_margin_usd")))
                + max(0.0, _f(p.get("boros_margin_usd")))
            )
        pos_locked += pm
    return pos_locked if pos_locked > 0.0 else agg_locked


def _extract_ex_ante_sleeve_btc_beta(sname: str, s_doc: dict[str, Any] | None) -> float | None:
    """Derive ex-ante BTC beta / net BTC exposure from sleeve state when OLS beta is unavailable."""
    if not isinstance(s_doc, dict):
        return None
    rt = dict_or_empty(s_doc.get("risk_telemetry"))
    for cand in (
        s_doc.get("net_btc_beta"),
        s_doc.get("ex_ante_btc_beta"),
        s_doc.get("beta_btc"),
        rt.get("net_btc_beta"),
    ):
        v = _opt_f(cand)
        if v is not None:
            return v
    eq = _f(s_doc.get("equity_usd"))
    positions = dict_or_empty(s_doc.get("positions"))
    if eq > 0.0 and positions:
        if sname == "listing_short_paper":
            signed_beta_usd = 0.0
            for p in positions.values():
                if not isinstance(p, dict):
                    continue
                btc_px = _f(p.get("last_btc_px"), _f(p.get("btc_entry_px")))
                btc_ntl = abs(_f(p.get("btc_size")) * btc_px) if btc_px > 0.0 else 0.0
                alt_ntl = abs(_f(p.get("notional_usd")))
                alt_beta = _f(p.get("btc_beta"), 1.0)
                signed_beta_usd += btc_ntl - alt_ntl * alt_beta
            return round(signed_beta_usd / eq, 4)
        has_beta_fields = any(
            isinstance(p, dict) and p.get("signed_notional_usd") is not None and p.get("btc_beta") is not None
            for p in positions.values()
        )
        if has_beta_fields:
            beta_usd = sum(
                _f(p.get("signed_notional_usd")) * _f(p.get("btc_beta"), 1.0)
                for p in positions.values()
                if isinstance(p, dict)
            )
            return round(beta_usd / eq, 4)
        # Direct unhedged BTC directional exposure fallback (single-leg positions with coin == BTC)
        btc_dir_usd = 0.0
        found_btc_dir = False
        for pkey, p in positions.items():
            if not isinstance(p, dict):
                continue
            sym = str(p.get("coin") or p.get("symbol") or pkey).strip().upper()
            if sym != "BTC":
                continue
            if any(k in p for k in ("spot_notional_usd", "perp_notional_usd", "other_dex", "cex_venue", "short_dex", "long_dex")):
                continue
            sn = _opt_f(p.get("signed_notional_usd"))
            if sn is not None:
                btc_dir_usd += sn
                found_btc_dir = True
            else:
                side_s = str(p.get("side") or "").strip().lower()
                ntl = abs(_f(p.get("notional_usd")))
                if ntl > 0.0 and side_s in {"long", "buy", "short", "sell"}:
                    btc_dir_usd += ntl if side_s in {"long", "buy"} else -ntl
                    found_btc_dir = True
        if found_btc_dir:
            return round(btc_dir_usd / eq, 4)
    return None


def _extract_hip3_leg_venues(pos: dict[str, Any]) -> tuple[str, str]:
    """Return ``(venue_leg_1, venue_leg_2)`` for a HIP-3 position, routing external DEX legs (e.g. lighter) out of HL."""
    def _norm_leg(dex_raw: Any, sym_raw: Any) -> str:
        d = str(dex_raw or "").strip().lower()
        if not d and ":" in str(sym_raw or ""):
            d = str(sym_raw).split(":", 1)[0].strip().lower()
        if d in _EXTERNAL_DEX_VENUES:
            return d
        if d and d not in _HL_INTERNAL_DEX_NAMES:
            return d
        return "hyperliquid"

    v_short = _norm_leg(pos.get("short_dex"), pos.get("short_symbol"))
    v_long = _norm_leg(pos.get("long_dex"), pos.get("long_symbol"))
    if v_short == "hyperliquid" and v_long == "hyperliquid":
        o_dex = str(pos.get("other_dex") or pos.get("cex_venue") or "").strip().lower()
        if o_dex and o_dex not in _HL_INTERNAL_DEX_NAMES:
            return "hyperliquid", o_dex
    return v_short, v_long


def _extract_cta_net_btc_usd(ap: dict[str, Any] | None, cta_alloc_usd: float) -> float:
    """Return signed BTC USD exposure held by ``crisis_cta`` (negative = net short).

    Prefers live ``positions_qty["BTC"] * mark_px`` (via ``last_closes`` / ``assets``),
    then ``assets["BTC"]["signed_notional_usd"]`` / ``notional_usd``, then
    ``weights["BTC"] * cta_alloc_usd``. Matches BTC keys case-insensitively.
    """
    if not isinstance(ap, dict):
        return 0.0
    cta_st = dict_or_empty(ap.get("cta_state"))
    if not cta_st:
        return 0.0

    def _is_btc_key(raw_k: Any) -> bool:
        k = str(raw_k or "").strip().upper()
        if ":" in k:
            k = k.split(":", 1)[1].strip()
        for suf in ("-PERP", "/USDC", "/USDT", "-USD", "PERP"):
            if k.endswith(suf) and k != suf:
                k = k[: -len(suf)].strip("-_/")
        return k == "BTC"

    pos_qty = dict_or_empty(cta_st.get("positions_qty"))
    last_closes = dict_or_empty(cta_st.get("last_closes"))
    assets = dict_or_empty(cta_st.get("assets"))
    weights = dict_or_empty(cta_st.get("weights"))

    # 1. Exact live quantity * mark price (already in Autopilot-allocated USD)
    qty_usd = 0.0
    found_qty = False
    for k, q_raw in pos_qty.items():
        if not _is_btc_key(k):
            continue
        q = _f(q_raw, 0.0)
        if abs(q) <= 1e-12:
            continue
        a_info = (
            assets[k]
            if isinstance(assets.get(k), dict)
            else dict_or_empty(assets.get("BTC"))
        )
        px = _f(
            last_closes.get(k),
            _f(
                last_closes.get("BTC"),
                _f(a_info.get("mark_px"), _f(a_info.get("last_close"), _f(a_info.get("price"), 0.0))),
            ),
        )
        if px > 0.0:
            qty_usd += q * px
            found_qty = True
    if found_qty:
        return qty_usd

    # 2. Signed notional in assets["BTC"]
    asset_usd = 0.0
    found_asset_ntl = False
    for k, a_info in assets.items():
        if not _is_btc_key(k) or not isinstance(a_info, dict):
            continue
        sn = _opt_f(a_info.get("signed_notional_usd"))
        if sn is not None:
            asset_usd += sn
            found_asset_ntl = True
        else:
            ntl = _opt_f(a_info.get("notional_usd"))
            side_s = str(a_info.get("side") or "").strip().lower()
            if ntl is not None and abs(ntl) > 0.0 and side_s in {"long", "buy", "short", "sell"}:
                asset_usd += abs(ntl) if side_s in {"long", "buy"} else -abs(ntl)
                found_asset_ntl = True
    if found_asset_ntl:
        return asset_usd

    # 3. CTA weight * allocation_usd
    alloc = max(0.0, _f(cta_alloc_usd, 0.0))
    if alloc <= 0.0:
        return 0.0
    btc_w = 0.0
    found_w = False
    for k, w_raw in weights.items():
        if _is_btc_key(k):
            btc_w += _f(w_raw, 0.0)
            found_w = True
    if not found_w:
        for k, a_info in assets.items():
            if _is_btc_key(k) and isinstance(a_info, dict) and _opt_f(a_info.get("weight")) is not None:
                btc_w += _f(a_info.get("weight"), 0.0)
                found_w = True
    if found_w:
        return btc_w * alloc
    return 0.0


def _allocate_external_venue_equity(
    strat: str,
    st: dict[str, Any],
    venues: list[str],
    eq_pool: float,
) -> dict[str, float]:
    """Allocate a sleeve's external-venue equity pool without locked-margin cancellation.

    Priority:
      1. Explicit per-venue equity/balance map in ``st`` (``venue_equity_usd``,
         ``per_venue_equity_usd``, ``venue_balances_usd``) normalized to ``eq_pool``.
      2. Explicit per-venue cap/share map in ``st`` (``venue_cap_shares``,
         ``max_venue_shares``, ``venue_weights``) normalized across ``venues``.
      3. Strategy cap-weighted allocation (``_CEX_VENUE_CAP_WEIGHTS`` for
         ``cex_dex_paper`` matching venue margin caps; equal-weighted across active
         external venues for ``cross_dex_paper`` and ``hip3_paper``).
    """
    if not venues or eq_pool <= 0.0:
        return {}
    for field in ("venue_equity_usd", "per_venue_equity_usd", "venue_balances_usd"):
        raw_map = st.get(field)
        if isinstance(raw_map, dict) and raw_map:
            norm_map = {str(k).strip().lower(): max(0.0, _f(val)) for k, val in raw_map.items()}
            vals = {v: norm_map.get(v, 0.0) for v in venues}
            tot = sum(vals.values())
            if tot > 0.0:
                return {v: eq_pool * (vals[v] / tot) for v in venues}
    for field in ("venue_cap_shares", "max_venue_shares", "venue_weights"):
        raw_map = st.get(field)
        if isinstance(raw_map, dict) and raw_map:
            norm_map = {str(k).strip().lower(): max(0.0, _f(val)) for k, val in raw_map.items()}
            vals = {v: norm_map.get(v, 0.0) for v in venues}
            tot = sum(vals.values())
            if tot > 0.0:
                return {v: eq_pool * (vals[v] / tot) for v in venues}
    if strat == "cex_dex_paper":
        weights = {v: _CEX_VENUE_CAP_WEIGHTS.get(v, 0.20) for v in venues}
    else:
        weights = {v: 1.0 for v in venues}
    tot_w = sum(weights.values())
    if tot_w <= 0.0:
        eq_each = eq_pool / len(venues)
        return {v: eq_each for v in venues}
    return {v: eq_pool * (weights[v] / tot_w) for v in venues}


def _compute_lookthrough_metrics(
    data_root: Path,
    *,
    ap_st: dict[str, Any] | None,
    overview: dict[str, Any] | None,
    analytics: dict[str, Any] | None,
) -> dict[str, Any]:
    ov = overview or {}
    ap = normalize_autopilot_state(
        ap_st if isinstance(ap_st, dict) else _read_json(portfolio_store(data_root).state),
        ticks_path=portfolio_store(data_root).ticks,
    )
    if not isinstance(ap, dict):
        return {
            "lookthrough_idle_cash_pct": None,
            "lookthrough_hlp_pct": None,
            "lookthrough_tier0_pct": None,
            "lookthrough_hyperevm_pct": None,
            "expected_blended_net_apr_pct": None,
            "expected_blended_gross_apr_pct": None,
            "expected_fund_fees_apr_pct": None,
            "expected_apr_source": None,
            "net_btc_beta": None,
        }

    master_eq = max(_f(ap.get("gross_equity_usd")), 0.0)
    sleeves = [s for s in (ap.get("sleeves") or []) if isinstance(s, dict)]
    alloc_map = dict_or_empty(ap.get("sleeve_allocations_usd"))

    sp_st = ov["spot_perp_paper"] if isinstance(ov.get("spot_perp_paper"), dict) else _read_json(data_root / "hl_spot_perp_paper" / "state.json")
    cd_st = ov["cross_dex_paper"] if isinstance(ov.get("cross_dex_paper"), dict) else _read_json(data_root / "hl_cross_dex_paper" / "state.json")
    cx_st = ov["cex_dex_paper"] if isinstance(ov.get("cex_dex_paper"), dict) else _read_json(data_root / "hl_cex_dex_paper" / "state.json")
    hp_st = ov["hip3_paper"] if isinstance(ov.get("hip3_paper"), dict) else _read_json(data_root / "hl_hip3_paper" / "state.json")
    sa_st = ov["stat_arb_paper"] if isinstance(ov.get("stat_arb_paper"), dict) else _read_json(data_root / "hl_stat_arb_paper" / "state.json")
    bo_st = ov["boros_paper"] if isinstance(ov.get("boros_paper"), dict) else _read_json(data_root / "hl_boros_paper" / "state.json")
    ma_st = ov["micro_alpha_paper"] if isinstance(ov.get("micro_alpha_paper"), dict) else _read_json(data_root / "hl_micro_alpha_paper" / "state.json")
    xs_st = ov["xsec_alpha_paper"] if isinstance(ov.get("xsec_alpha_paper"), dict) else _read_json(data_root / "hl_xsec_alpha_paper" / "state.json")
    xsfs_st = ov["xs_funding_shock_paper"] if isinstance(ov.get("xs_funding_shock_paper"), dict) else _read_json(data_root / "hl_xs_funding_shock_paper" / "state.json")
    xssv_st = ov["xs_session_vol_paper"] if isinstance(ov.get("xs_session_vol_paper"), dict) else _read_json(data_root / "hl_xs_session_vol_paper" / "state.json")
    xsclv_st = ov["xs_clv_pressure_paper"] if isinstance(ov.get("xs_clv_pressure_paper"), dict) else _read_json(data_root / "hl_xs_clv_pressure_paper" / "state.json")
    xsfvr_st = ov["xs_funding_vr_paper"] if isinstance(ov.get("xs_funding_vr_paper"), dict) else _read_json(data_root / "hl_xs_funding_vr_paper" / "state.json")
    ls_st = ov["listing_short_paper"] if isinstance(ov.get("listing_short_paper"), dict) else _read_json(data_root / "hl_listing_short_paper" / "state.json")
    ys_snap = ov["yield_stack"] if isinstance(ov.get("yield_stack"), dict) else _read_json(data_root / "hl_hyperevm_yield_stack" / "snapshot.json")
    hlp_apr = _f((ov.get("hlp_metrics") or {}).get("apr_pct"), _f((sp_st or {}).get("hlp_apr_pct"), 0.0))
    ap_rt_lt = dict_or_empty(ap.get("risk_telemetry"))
    reserve_blocked = dict_or_empty(ap_rt_lt.get("reserve_guard")).get("blocked") is True
    tier0_apr = _f(ap_rt_lt.get("tier0_lending_apr_pct"), 5.0)
    # The autopilot's own per-sleeve expected APRs (robust XS estimate, quote/track blends, CTA prior):
    # the allocator sizes weights on these, so the reported fund expectation must use the same numbers
    # rather than re-annualizing short raw tracks here (which overstated XS sleeves by tens of points).
    ap_breakdown = dict_or_empty(ap_rt_lt.get("expected_apr_breakdown"))

    def _ap_expected_apr(sname: str) -> float | None:
        return _opt_f(dict_or_empty(ap_breakdown.get(sname)).get("expected_apr_pct"))

    ys_best_apr = _f(ap.get("yield_stack_apr_pct"), 0.0) if isinstance(ap, dict) else 0.0
    if ys_best_apr <= 0.0 and isinstance(ys_snap, dict):
        from hl_quant.hl_hyperevm_yield_stack import is_allocatable_yield_stack_strategy

        strats = [r for r in (ys_snap.get("strategies") or []) if isinstance(r, dict) and is_allocatable_yield_stack_strategy(r)]
        if strats:
            ys_best_apr = max(_f(r.get("net_deposit_apr_pct")) for r in strats)

    sleeve_docs: dict[str, dict[str, Any] | None] = {
        "spot_perp_paper": sp_st,
        "cross_dex_paper": cd_st,
        "cex_dex_paper": cx_st,
        "hip3_paper": hp_st,
        "stat_arb_paper": sa_st,
        "boros_paper": bo_st,
        "micro_alpha_paper": ma_st,
        "xsec_alpha_paper": xs_st,
        "xs_funding_shock_paper": xsfs_st,
        "xs_session_vol_paper": xssv_st,
        "xs_clv_pressure_paper": xsclv_st,
        "xs_funding_vr_paper": xsfvr_st,
        "listing_short_paper": ls_st,
    }

    idle_cash_usd = 0.0
    hlp_usd = 0.0
    tier0_usd = 0.0
    ys_usd = 0.0
    weighted_apr_sum = 0.0
    net_beta_sum = 0.0

    lb_beta: dict[str, float] = {}
    lb_days: dict[str, float] = {}
    lb_rows_by_id: dict[str, dict[str, Any]] = {}
    if isinstance(analytics, dict):
        btc_rows = ((analytics.get("market_exposure") or {}).get("BTC") or {}).get("rows") or []
        for row in btc_rows:
            if isinstance(row, dict) and row.get("id") and _opt_f(row.get("beta")) is not None:
                lb_beta[str(row["id"])] = _f(row["beta"])
        for row in analytics.get("leaderboard") or []:
            if not isinstance(row, dict) or not row.get("id"):
                continue
            rid = str(row["id"])
            lb_rows_by_id[rid] = row
            if row.get("beta_btc") is not None:
                lb_beta.setdefault(rid, _f(row["beta_btc"]))
            if row.get("days_tracked") is not None:
                lb_days[rid] = max(0.0, _f(row["days_tracked"]))
    lb_beta_aliases: dict[str, float | None] = {
        "spot_perp_paper": lb_beta.get("spot_perp") if "spot_perp" in lb_beta else lb_beta.get("spot_perp_paper"),
        "cross_dex_paper": lb_beta.get("cross_dex") if "cross_dex" in lb_beta else lb_beta.get("cross_dex_paper"),
        "cex_dex_paper": lb_beta.get("cex_dex_paper") if "cex_dex_paper" in lb_beta else lb_beta.get("cex_dex"),
        "hip3_paper": lb_beta.get("hip3_paper") if "hip3_paper" in lb_beta else lb_beta.get("hip3"),
        "stat_arb_paper": lb_beta.get("stat_arb_paper") if "stat_arb_paper" in lb_beta else lb_beta.get("stat_arb"),
        "boros_paper": lb_beta.get("boros_paper") if "boros_paper" in lb_beta else lb_beta.get("boros"),
        "micro_alpha_paper": lb_beta.get("micro_alpha_paper") if "micro_alpha_paper" in lb_beta else lb_beta.get("micro_alpha"),
        "xsec_alpha_paper": lb_beta.get("xsec_alpha_paper"),
        "xs_funding_shock_paper": lb_beta.get("xs_funding_shock_paper"),
        "xs_session_vol_paper": lb_beta.get("xs_session_vol_paper"),
        "xs_clv_pressure_paper": lb_beta.get("xs_clv_pressure_paper"),
        "xs_funding_vr_paper": lb_beta.get("xs_funding_vr_paper"),
        "listing_short_paper": lb_beta.get("listing_short_paper") if "listing_short_paper" in lb_beta else lb_beta.get("listing_short"),
    }

    def _estimate_lookthrough_sleeve_apr_pct(
        sname: str,
        s_doc: dict[str, Any],
        *,
        s_eq: float,
        s_swept_t0: float,
        s_hlp: float,
    ) -> float:
        swept_reserve_apr = (s_swept_t0 / s_eq) * tier0_apr + (s_hlp / s_eq) * hlp_apr
        if sname in ("stat_arb_paper", "micro_alpha_paper", "xsec_alpha_paper", "xs_funding_shock_paper", "xs_session_vol_paper", "xs_clv_pressure_paper", "xs_funding_vr_paper"):
            cum_ret: float | None = None
            tot_h = 0.0
            folder = _STRATEGY_FOLDERS.get(sname)
            if folder:
                t_df = _read_parquet_cached(data_root / folder / "ticks.parquet")
                ts_col = (
                    "tick_ms"
                    if (t_df is not None and "tick_ms" in t_df.columns)
                    else ("ts_ms" if (t_df is not None and "ts_ms" in t_df.columns) else None)
                )
                if t_df is not None and not t_df.empty and "equity_usd" in t_df.columns and ts_col is not None:
                    valid_df = (
                        t_df[[ts_col, "equity_usd"]]
                        .rename(columns={ts_col: "tick_ms"})
                        .apply(pd.to_numeric, errors="coerce")
                        .dropna()
                        .sort_values("tick_ms")
                    )
                    if len(valid_df) >= 2 and float(valid_df["equity_usd"].iloc[0]) > 0.0:
                        span_h = (float(valid_df["tick_ms"].iloc[-1]) - float(valid_df["tick_ms"].iloc[0])) / 3_600_000.0
                        if span_h >= 6.0:
                            cum_ret = (float(valid_df["equity_usd"].iloc[-1]) / float(valid_df["equity_usd"].iloc[0])) - 1.0
                            tot_h = span_h
            if cum_ret is None:
                st_cap = _f(s_doc.get("starting_capital_usd"), 0.0)
                days_t = lb_days.get(sname, 0.0)
                if st_cap > 0.0 and days_t >= 1.0:
                    cum_ret = (s_eq / st_cap) - 1.0
                    tot_h = days_t * 24.0
            if cum_ret is not None and tot_h >= 6.0:
                is_xsec_sleeve = sname in _XSEC_ENGINE_SLEEVES
                ann_cap_hi = 75.0 if (is_xsec_sleeve and cum_ret > 0.0 and tot_h >= 24.0) else 45.0
                shrink_h = 72.0 if (is_xsec_sleeve and tot_h >= 24.0) else 168.0
                ann_realized = max(-25.0, min(ann_cap_hi, cum_ret * (8760.0 / tot_h) * 100.0))
                w_obs = min(0.85, tot_h / (tot_h + shrink_h))
                shrunk_apr = w_obs * ann_realized + (1.0 - w_obs) * tier0_apr
                return max(swept_reserve_apr, shrunk_apr) if shrunk_apr >= tier0_apr else shrunk_apr
            return swept_reserve_apr

        if sname == "cex_dex_paper" and isinstance(s_doc.get("positions"), dict) and s_doc["positions"]:
            projected = sum(
                abs(_f(p.get("leg_notional_usd") or p.get("hl_notional_usd") or p.get("notional_usd")))
                * projected_spread_apr(p, _f(p.get("live_spread_apr_pct"), _f(p.get("entry_spread_apr_pct"))))
                for p in s_doc["positions"].values() if isinstance(p, dict)
            )
            return projected / s_eq + swept_reserve_apr
        explicit_apr_opt = _opt_f(s_doc.get("blended_portfolio_apr_pct"))
        if explicit_apr_opt is not None:
            return explicit_apr_opt
        active_carry_apr = 0.0
        if isinstance(s_doc.get("positions"), dict) and s_doc["positions"]:
            active_carry_apr = sum(
                _f(p.get("leg_notional_usd") or p.get("hl_notional_usd") or p.get("notional_usd")) * _f(p.get("live_spread_apr_pct"))
                for p in s_doc["positions"].values()
                if isinstance(p, dict)
            ) / s_eq
        return active_carry_apr + swept_reserve_apr

    seen_sleeves: set[str] = set()
    sleeve_iter: list[tuple[str, float, float]] = []
    for s in sleeves:
        sname = str(s.get("name") or "")
        if not sname:
            continue
        seen_sleeves.add(sname)
        alloc = max(0.0, _f(s.get("allocation_usd"), _f(alloc_map.get(sname))))
        wt = _f(s.get("actual_weight_pct")) / 100.0 if s.get("actual_weight_pct") is not None else (alloc / master_eq if master_eq > 0 else 0.0)
        sleeve_iter.append((sname, alloc, wt))
    for sname, alloc in alloc_map.items():
        if sname not in seen_sleeves:
            a_v = max(0.0, _f(alloc))
            sleeve_iter.append((str(sname), a_v, a_v / master_eq if master_eq > 0 else 0.0))

    master_cash_usd = 0.0
    active_risk_weight = 0.0
    cta_btc_counted = False
    sleeve_est_apr_map: dict[str, float] = {}
    sleeve_swept_frac_map: dict[str, float] = {}
    for sname, alloc, wt in sleeve_iter:
        if alloc <= 0.0 and wt <= 0.0:
            continue
        if sname == "uninvested_cash":
            idle_cash_usd += alloc
            master_cash_usd += alloc
            continue
        ap_apr = _ap_expected_apr(sname)
        if sname == "tier0_lending_reserve":
            tier0_usd += alloc
            if not reserve_blocked:
                weighted_apr_sum += wt * (ap_apr if ap_apr is not None else tier0_apr)
            continue
        if sname == "hlp_savings_reserve":
            hlp_usd += alloc
            weighted_apr_sum += wt * (ap_apr if ap_apr is not None else hlp_apr)
            continue
        if sname == "hyperevm_yield_stack":
            ys_usd += alloc
            if not reserve_blocked:
                weighted_apr_sum += wt * (ap_apr if ap_apr is not None else ys_best_apr)
            continue
        if sname == "crisis_cta":
            active_risk_weight += wt
            cta_btc_counted = True
            eff_cta_alloc = alloc if alloc > 0.0 else (wt * master_eq if master_eq > 0.0 else 0.0)
            cta_btc_usd = _extract_cta_net_btc_usd(ap, eff_cta_alloc)
            if master_eq > 0.0 and abs(cta_btc_usd) > 1e-6:
                net_beta_sum += cta_btc_usd / master_eq
            else:
                cta_w = ((ap.get("cta_state") or {}).get("weights") or {}) if isinstance(ap.get("cta_state"), dict) else {}
                btc_w = _f(cta_w.get("BTC"))
                net_beta_sum += wt * btc_w
            cta_swept_t0, cta_unswept_cash = _cta_idle_cash_and_swept_tier0(ap, alloc)
            if reserve_blocked:
                cta_unswept_cash += cta_swept_t0
                cta_swept_t0 = 0.0
            tier0_usd += cta_swept_t0
            idle_cash_usd += cta_unswept_cash
            cta_idle_apr = ((cta_swept_t0 / alloc) * tier0_apr) if alloc > 0.0 else 0.0
            cta_lb = lb_rows_by_id.get("crisis_cta") or {}
            cta_days = _f(cta_lb.get("days_tracked"), 0.0)
            cta_sp = _f(cta_lb.get("share_price_gross"), 0.0)
            if ap_apr is not None:
                weighted_apr_sum += wt * ap_apr
            elif cta_days >= 3.0 and cta_sp > 0.0:
                ann_cta = max(-15.0, min(25.0, (cta_sp - 1.0) * (365.0 / cta_days) * 100.0))
                w_cta = min(0.75, (cta_days * 24.0) / (cta_days * 24.0 + 336.0))
                cta_est_apr = cta_idle_apr + w_cta * ann_cta
                weighted_apr_sum += wt * cta_est_apr
            else:
                weighted_apr_sum += wt * cta_idle_apr
            continue

        active_risk_weight += wt
        s_doc = sleeve_docs.get(sname)
        if isinstance(s_doc, dict):
            s_eq = max(_f(s_doc.get("equity_usd")), 1.0)
            s_locked = _compute_sleeve_locked_usd(sname, s_doc)
            cash_info = extract_sleeve_cash_and_sweep(s_doc, eq=s_eq, locked=s_locked, tier0_apr=tier0_apr)
            s_hlp = float(cash_info["hlp_reserve_usd"])
            s_swept_t0 = float(cash_info["tier0_swept_usd"])
            unallocated_in_sleeve = float(cash_info["uninvested_cash_usd"])
            hlp_usd += alloc * min(1.0, s_hlp / s_eq)
            tier0_usd += alloc * min(1.0, s_swept_t0 / s_eq)
            idle_cash_usd += alloc * min(1.0, unallocated_in_sleeve / s_eq)

            s_apr = (
                ap_apr
                if ap_apr is not None
                else _estimate_lookthrough_sleeve_apr_pct(
                    sname,
                    s_doc,
                    s_eq=s_eq,
                    s_swept_t0=s_swept_t0,
                    s_hlp=s_hlp,
                )
            )
            sleeve_est_apr_map[sname] = s_apr
            sleeve_swept_frac_map[sname] = min(1.0, max(0.0, s_swept_t0 / s_eq))
            weighted_apr_sum += wt * s_apr
        s_ols_beta = lb_beta_aliases.get(sname)
        if s_ols_beta is not None:
            s_eff_beta = s_ols_beta
        else:
            ex_ante_b = _extract_ex_ante_sleeve_btc_beta(sname, s_doc)
            s_eff_beta = ex_ante_b if ex_ante_b is not None else 0.0
        net_beta_sum += wt * s_eff_beta

    # Capture live CTA BTC exposure even if crisis_cta was omitted from sleeve_iter
    if not cta_btc_counted and master_eq > 0.0:
        cta_btc_extra = _extract_cta_net_btc_usd(ap, _f(alloc_map.get("crisis_cta")))
        if abs(cta_btc_extra) > 1e-6:
            net_beta_sum += cta_btc_extra / master_eq

    # Add disjoint yield-bearing margin collateral & standing cross-sleeve margin netting recycle APR
    cap_eff_lt = dict_or_empty(ap_rt_lt.get("capital_efficiency"))
    if cap_eff_lt.get("yield_bearing_margin_enabled"):
        weighted_apr_sum += max(0.0, _f(cap_eff_lt.get("portfolio_incremental_apr_pct"), 0.0))
    if cap_eff_lt.get("standing_margin_netting_recycle_enabled") and not reserve_blocked:
        raw_recycled_lt = cap_eff_lt.get("recycled_hc_margin_usd")
        if raw_recycled_lt is not None and master_eq > 0.0:
            recycled_principal_lt = max(0.0, _f(raw_recycled_lt, 0.0))
            weighted_apr_sum += (recycled_principal_lt / master_eq) * max(0.0, tier0_apr)
        else:
            recycle_apr_lt = max(0.0, _f(ap_rt_lt.get("standing_margin_recycle_apr_pct"), 0.0))
            hc_locked_lt = _f(cap_eff_lt.get("hc_locked_margin_usd"), -1.0)
            if hc_locked_lt >= 0.0 and master_eq > 0.0:
                recycle_apr_lt = min(recycle_apr_lt, (0.50 * hc_locked_lt / master_eq) * max(0.0, tier0_apr))
            weighted_apr_sum += recycle_apr_lt

    # Add gated Portable Alpha Overlay net excess APR (strictly excluding internal Tier-0 sweep yield
    # and deducting Tier-0 opportunity cost of incremental HyperCore margin — zero double-counting).
    pa_lt = dict_or_empty(ap_rt_lt.get("portable_alpha"))
    if pa_lt.get("enabled") and isinstance(pa_lt.get("overlay_usd"), dict) and master_eq > 0.0:
        ov_margin_lt = (
            dict_or_empty(pa_lt.get("per_sleeve_overlay_margin_usd"))
        )
        for ov_s, raw_ov_u in pa_lt["overlay_usd"].items():
            ov_u = max(0.0, _f(raw_ov_u, 0.0))
            if ov_u <= 0.01:
                continue
            ov_s_str = str(ov_s)
            if ov_s_str in sleeve_est_apr_map:
                ov_s_apr = sleeve_est_apr_map[ov_s_str]
                ov_swept_frac = sleeve_swept_frac_map.get(ov_s_str, 0.0)
            else:
                ov_doc = sleeve_docs.get(ov_s_str)
                if not isinstance(ov_doc, dict):
                    continue
                ov_eq = max(_f(ov_doc.get("equity_usd")), 1.0)
                ov_locked = _compute_sleeve_locked_usd(ov_s_str, ov_doc)
                ov_cash = extract_sleeve_cash_and_sweep(ov_doc, eq=ov_eq, locked=ov_locked, tier0_apr=tier0_apr)
                ov_swept_t0 = float(ov_cash["tier0_swept_usd"])
                ov_hlp = float(ov_cash["hlp_reserve_usd"])
                ov_swept_frac = min(1.0, max(0.0, ov_swept_t0 / ov_eq))
                ov_s_apr = _estimate_lookthrough_sleeve_apr_pct(
                    ov_s_str,
                    ov_doc,
                    s_eq=ov_eq,
                    s_swept_t0=ov_swept_t0,
                    s_hlp=ov_hlp,
                )
            ov_wt = ov_u / master_eq
            ov_excess_apr = ov_s_apr - ov_swept_frac * tier0_apr
            ov_m_u = (
                max(0.0, _f(ov_margin_lt.get(ov_s_str), 0.0))
                if ov_s_str in ov_margin_lt
                else ov_u * max(0.0, 1.0 - ov_swept_frac)
            )
            weighted_apr_sum += ov_wt * ov_excess_apr - (ov_m_u / master_eq) * max(0.0, tier0_apr)

    gross_apr_sum = weighted_apr_sum
    # Fund fees, as the autopilot charges them (fee_accounting): the management fee on its fee base
    # (passive reserves exempt) and the performance fee on the return above the Tier-0 hurdle.
    mgmt_pct = _opt_f(ap_rt_lt.get("mgmt_fee_annual_pct"))
    mgmt_mult = _opt_f(ap_rt_lt.get("mgmt_fee_base_mult"))
    if mgmt_mult is None and active_risk_weight > 0.0 and master_eq > 0.0:
        mgmt_mult = max(0.0, 1.0 - (tier0_usd + hlp_usd + ys_usd + master_cash_usd) / master_eq)
    mgmt_fee_apr = (1.0 if mgmt_pct is None else max(0.0, mgmt_pct)) * max(0.0, min(1.0, mgmt_mult or 0.0))
    weighted_apr_sum -= mgmt_fee_apr
    perf_pct = _opt_f(ap_rt_lt.get("perf_fee_pct"))
    perf_fee_apr = 0.0
    if perf_pct is not None and perf_pct > 0.0:
        # fee_accounting grows the hurdle at the Tier-0 benchmark even while the reserve guard blocks
        # allocations to it, so the hurdle does not depend on reserve eligibility here either.
        hurdle_apr = tier0_apr if ap_rt_lt.get("perf_fee_hurdle_tier0") is True else 0.0
        perf_fee_apr = (perf_pct / 100.0) * max(0.0, weighted_apr_sum - hurdle_apr)
        weighted_apr_sum -= perf_fee_apr

    if master_eq <= 0.0:
        return {
            "lookthrough_idle_cash_pct": 0.0,
            "lookthrough_hlp_pct": 0.0,
            "lookthrough_tier0_pct": 0.0,
            "lookthrough_hyperevm_pct": 0.0,
            "expected_blended_net_apr_pct": 0.0,
            "expected_blended_gross_apr_pct": 0.0,
            "expected_fund_fees_apr_pct": 0.0,
            "expected_apr_source": None,
            "net_btc_beta": 0.0,
        }

    return {
        "lookthrough_idle_cash_pct": round((idle_cash_usd / master_eq) * 100.0, 2),
        "lookthrough_hlp_pct": round((hlp_usd / master_eq) * 100.0, 2),
        "lookthrough_tier0_pct": round((tier0_usd / master_eq) * 100.0, 2),
        "lookthrough_hyperevm_pct": round((ys_usd / master_eq) * 100.0, 2),
        "expected_blended_net_apr_pct": round(weighted_apr_sum, 2),
        "expected_blended_gross_apr_pct": round(gross_apr_sum, 2),
        "expected_fund_fees_apr_pct": round(mgmt_fee_apr + perf_fee_apr, 2),
        "expected_apr_source": "autopilot" if ap_breakdown else "lookthrough",
        "net_btc_beta": round(net_beta_sum, 4),
    }


def _cta_idle_cash_and_swept_tier0(ap: dict[str, Any] | None, alloc_usd: float) -> tuple[float, float]:
    """Split uninvested ``crisis_cta`` allocation into ``(swept_tier0_usd, unswept_idle_cash_usd)``.

    When ``enable_cta_collateral_yield`` is active (evidenced by ``idle_collateral_swept_share``,
    ``collateral_yield_enabled``, or positive ``cum_collateral_yield_usd``), up to 90% of uninvested
    CTA collateral earns live Tier-0 lending yield rather than sitting as 0% idle cash.
    """
    alloc = max(0.0, _f(alloc_usd))
    if alloc <= 0.0:
        return 0.0, 0.0
    cta_st = ap["cta_state"] if isinstance(ap, dict) and isinstance(ap.get("cta_state"), dict) else {}
    cta_w = dict_or_empty(cta_st.get("weights"))
    cta_gross = min(1.0, sum(abs(_f(w)) for w in cta_w.values()))
    uninvested_frac = max(0.0, 1.0 - cta_gross)
    if uninvested_frac <= 0.0:
        return 0.0, 0.0
    explicit_swept = _opt_f(cta_st.get("idle_collateral_swept_share"))
    if explicit_swept is not None:
        swept_frac = min(uninvested_frac, max(0.0, explicit_swept))
    elif bool(cta_st.get("collateral_yield_enabled")) or _f(cta_st.get("cum_collateral_yield_usd")) > 0.0:
        swept_frac = min(uninvested_frac, 0.90)
    else:
        swept_frac = 0.0
    swept_usd = alloc * swept_frac
    unswept_usd = alloc * max(0.0, uninvested_frac - swept_frac)
    return swept_usd, unswept_usd


def _detect_day0_bootstrap_cost_usd(
    ap_ticks_df: pd.DataFrame | None,
    rebal_df: pd.DataFrame | None,
    *,
    starting_capital_usd: float,
) -> float:
    """Detect Day-0 initial portfolio allocation cost when omitted from ``rebalances.parquet``."""
    if ap_ticks_df is None or ap_ticks_df.empty or starting_capital_usd <= 0.0:
        return 0.0
    row0 = ap_ticks_df.iloc[0]
    row0_ts = _row_ts_ms({str(k): v for k, v in row0.items()})
    first_rebal_ts = 0
    if rebal_df is not None and not rebal_df.empty:
        reb_ts_list = [_row_ts_ms(rec) for rec in string_records(rebal_df)]
        pos_reb_ts = [t for t in reb_ts_list if t > 0]
        if pos_reb_ts:
            first_rebal_ts = min(pos_reb_ts)
    row0_rebalanced = bool(row0.get("rebalanced", False))
    row0_before_first_rebal = row0_ts > 0 and first_rebal_ts > 0 and row0_ts < first_rebal_ts - 60_000
    if row0_rebalanced and not row0_before_first_rebal:
        return 0.0
    row0_reb = abs(_f(row0.get("rebalance_cost_usd"), 0.0)) if "rebalance_cost_usd" in ap_ticks_df.columns else 0.0
    if row0_reb > 0.0:
        return round(row0_reb, 2)
    row0_eq_col = next((c for c in ("gross_equity_usd", "equity_usd") if c in ap_ticks_df.columns), None)
    if row0_eq_col is not None:
        row0_eq = _f(row0.get(row0_eq_col), starting_capital_usd)
        gap0 = starting_capital_usd - row0_eq
        if 0.0 < gap0 <= starting_capital_usd * 0.002:
            return round(gap0, 2)
    return 0.0


def _sleeve_daily_returns(path: Path) -> pd.Series | None:
    df = _read_parquet_cached(path)
    if df is None or df.empty:
        return None
    ts_col = next((c for c in ("tick_ms", "ts_ms") if c in df.columns), None)
    eq_col = next((c for c in ("equity_usd", "gross_equity_usd", "share_price") if c in df.columns), None)
    if not ts_col or not eq_col:
        return None
    work = df[[ts_col, eq_col]].dropna().copy()
    if len(work) < 2:
        return None
    work["day"] = pd.to_datetime(work[ts_col], unit="ms", utc=True).dt.floor("D")
    daily = work.groupby("day")[eq_col].last().astype(float)
    rets = daily.pct_change().dropna()
    return rets if len(rets) >= 2 else None


def _sleeve_intraday_nav_move_24h_pct(path: Path) -> float:
    """Compute max intraday 24h sleeve NAV move (%) from raw ticks (works from Day 1)."""
    df = _read_parquet_cached(path)
    if df is None or df.empty:
        return 0.0
    ts_col = next((c for c in ("tick_ms", "ts_ms") if c in df.columns), None)
    eq_col = next((c for c in ("net_equity_usd", "equity_usd", "gross_equity_usd", "share_price") if c in df.columns), None)
    if not ts_col or not eq_col:
        return 0.0
    work = df[[ts_col, eq_col]].apply(pd.to_numeric, errors="coerce").dropna().sort_values(ts_col)
    if len(work) < 2:
        return 0.0
    ts_vals = work[ts_col].to_numpy(dtype="int64")
    eq_vals = work[eq_col].to_numpy(dtype="float64")
    last_ts = int(ts_vals[-1])
    cut_24h = last_ts - 86_400_000
    in_win_idx = [i for i, t in enumerate(ts_vals) if int(t) >= cut_24h]
    if not in_win_idx:
        return 0.0
    first_in = in_win_idx[0]
    # Include the immediately preceding tick only when close to the 24h boundary (<= 4h prior),
    # never bridging multi-day gaps into a synthetic 24h move.
    if first_in > 0 and int(ts_vals[first_in - 1]) >= cut_24h - 4 * 3_600_000:
        start_idx = first_in - 1
    else:
        start_idx = first_in
    win_eq = eq_vals[start_idx:]
    if len(win_eq) < 2:
        return 0.0
    base_eq = float(win_eq[0])
    end_eq = float(win_eq[-1])
    if base_eq <= 0.0:
        return 0.0
    net_move_pct = abs((end_eq / base_eq) - 1.0) * 100.0
    range_move_pct = ((float(win_eq.max()) - float(win_eq.min())) / base_eq) * 100.0
    return max(net_move_pct, range_move_pct)
