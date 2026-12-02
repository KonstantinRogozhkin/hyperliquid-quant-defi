"""Native Single-Venue HyperCore Spot + Perp Funding Arb + 10% HLP Reserve Engine.

Inspired by Neutral Trade's flagship *Hyperliquid Funding Arb* strategy (zero bridges,
zero CEX counterparty risk, ~1.3x–1.5x low leverage, 10% USDC reserve in HLP Vault),
upgraded with HyperCore L2 depth VWAP pricing, proxy-hedge basis guardrails (e.g. XAUT0/PAXG),
optional Pendle Boros fixed-rate lock discovery, automatic margin-drift rebalancing,
bounded NAV sanity checks, and live Risk & Exposure telemetry (30D avg/max leverage,
venue concentration, and market-cap tier breakdown).

100% read-only against Mainnet public APIs; zero live orders placed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import html
import json
import math
from pathlib import Path
import time
from typing import Any

import httpx
import pandas as pd

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_boros_fixed_funding as boros
from hl_quant import hl_hyperevm_defi as evm
from hl_quant import persistence_clock as pc
from hl_quant.hl_telemetry_diagnostics import record_gate_rejection, update_position_excursion
from hl_quant.persistence_clock import advance_streak, streak_count, update_streak_map

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
HOURS_PER_YEAR = 8760.0
# A NAV-guard clamp is confirmed (accepted) by a tick at least this much later.
NAV_GUARD_CONFIRM_MS = 3_600_000

# Canonical HyperCore spot token -> HyperCore perpetual symbol aliases.
# Unit bridge tokens (UBTC, UETH, USOL, ...) represent 1:1 native assets on HyperCore.
SPOT_TO_PERP_ALIASES: dict[str, str] = {
    "UBTC": "BTC",
    "UETH": "ETH",
    "USOL": "SOL",
    "UZEC": "ZEC",
    "UPUMP": "PUMP",
    "UFART": "FARTCOIN",
    "UXPL": "XPL",
    "UBONK": "kBONK",
    "UENA": "ENA",
    "USUI": "SUI",
    "UAAVE": "AAVE",
    "ULINK": "LINK",
    "FXRP": "XRP",
    "ONEAR": "NEAR",
    "HXMR": "XMR",
    "XMR2": "XMR",
    "XAUT0": "PAXG",
    "PAXG": "PAXG",
}

# Cross-issuer proxy hedges carry issuer/peg spread risk (treated with stricter basis limits & half size).
PROXY_HEDGE_PAIRS: set[tuple[str, str]] = {
    ("XAUT0", "PAXG"),
    ("XMR2", "XMR"),
}

# Market-cap / asset-class classification for Risk & Exposure telemetry.
LARGE_CAP_COINS: set[str] = {"BTC", "ETH", "SOL", "XRP", "HYPE", "BNB", "ADA", "DOGE", "AVAX", "LINK", "SUI"}
MID_CAP_COINS: set[str] = {"ZEC", "XMR", "NEAR", "AAVE", "ENA", "TAO", "UNI", "LTC", "ARB", "OP", "APT"}
GOLD_RWA_COINS: set[str] = {"PAXG", "XAUT", "XAUT0"}


def classify_asset_tier(perp_coin: str) -> str:
    """Classify perp underlying into Neutral-style market-cap / asset-class risk tiers."""
    c = perp_coin.upper()
    if c in GOLD_RWA_COINS:
        return "Gold RWA"
    if c in LARGE_CAP_COINS:
        return "Crypto - Large Cap"
    if c in MID_CAP_COINS:
        return "Crypto - Mid Cap"
    return "Crypto - Small/Meme"


def _f(v: object, default: float = 0.0) -> float:
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def _append_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    new_df = pd.DataFrame(rows)
    if path.is_file():
        old = pd.read_parquet(path)
        combined = pd.concat([old, new_df], ignore_index=True)
    else:
        combined = new_df
    tmp = path.with_suffix(".tmp.parquet")
    combined.to_parquet(tmp, index=False)
    tmp.replace(path)


@dataclass(frozen=True, slots=True)
class SpotPerpOpportunity:
    base_symbol: str  # HyperCore perp symbol (e.g. "BTC", "HYPE", "PAXG")
    spot_pair: str  # HyperCore spot l2Book coin key (e.g. "@142", "@107", "PURR/USDC")
    spot_token: str  # Spot token symbol (e.g. "UBTC", "HYPE", "XAUT0")
    quote_token: str
    asset_tier: str
    is_proxy_hedge: bool
    only_isolated: bool
    max_leverage: int
    spot_mid_px: float
    perp_mark_px: float
    perp_oracle_px: float
    mark_basis_bps: float  # (perp_mark - spot_mid) / spot_mid * 1e4
    funding_rate_h: float
    funding_apr_pct: float
    spot_day_vol_usd: float
    perp_day_vol_usd: float
    perp_oi_usd: float
    entry_l2_slip_bps: float | None
    exec_basis_bps: float | None  # positive = sell perp above spot ask (favorable entry!)
    l2_full_fill_ok: bool
    one_way_fee_bps: float  # spot_fee + perp_fee for entering one unit of hedged notional
    capital_efficiency_pct: float  # L / (L + 1) * 100
    net_deposit_apr_pct: float  # funding_apr * cap_eff
    boros_fixed_apr_pct: float | None
    payback_hours: float | None
    eligible: bool
    reject_reason: str
    direction: str = "forward"  # "forward" (long spot + short perp) or "reverse" (short spot borrow + long perp)
    borrow_apr_pct: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SpotPerpScanSnapshot:
    observed_at_ms: int
    observed_at_utc: str
    hlp_apr_pct: float
    hlp_tvl_usd: float
    clip_usd: float
    target_perp_leverage: float
    use_maker_fees: bool
    opportunities: list[SpotPerpOpportunity]

    def to_dict(self) -> dict[str, Any]:
        return {
            "observed_at_ms": self.observed_at_ms,
            "observed_at_utc": self.observed_at_utc,
            "hlp_apr_pct": self.hlp_apr_pct,
            "hlp_tvl_usd": self.hlp_tvl_usd,
            "clip_usd": self.clip_usd,
            "target_perp_leverage": self.target_perp_leverage,
            "use_maker_fees": self.use_maker_fees,
            "opportunities": [o.to_dict() for o in self.opportunities],
        }


@dataclass(frozen=True, slots=True)
class SpotPerpPaperConfig:
    starting_capital_usd: float = 100_000.0
    hlp_reserve_share: float = 0.10  # 10% of equity deployed to HLP Vault (Neutral Trade benchmark)
    max_hlp_reserve_share: float = 0.15  # Hard risk cap on HLP reserve
    min_cash_buffer_share: float = 0.05  # Keep >= 5% free USDC for margin top-ups
    max_slots: int = 6
    slot_equity_usd: float = 14_000.0  # Total capital per full slot (split into spot + perp margin)
    proxy_slot_scale: float = 0.5  # Half-size clip on cross-issuer proxies (e.g. XAUT0 -> PAXG)
    isolated_slot_scale: float = 0.5  # Half-size clip on onlyIsolated perp markets
    target_perp_leverage: float = 2.0  # cap_eff = 2/3 -> portfolio gross leverage ~1.2x-1.4x
    max_perp_leverage: float = 3.5  # Rebalance deadband trigger if rally pushes perp lev > 3.5x
    min_spot_vol_usd: float = 200_000.0
    min_perp_vol_usd: float = 1_000_000.0
    entry_apr_pct: float = 8.0  # Enter when positive funding >= 8% APR
    exit_apr_pct: float = 2.0  # Hysteresis exit if funding stays below 2% APR
    hard_flip_apr_pct: float = -15.0  # Moderate/deep negative funding flip threshold
    emergency_flip_apr_pct: float = -40.0  # Immediate 1-tick exit on extreme negative funding flip
    hard_flip_confirm_ticks: int = 1  # Spaced ticks required when emergency_flip_apr_pct < apr <= hard_flip_apr_pct
    payback_bleed_exit_cost_ratio: float = 0.0  # > 0 suppresses pre-payback negative-APR exit if 8h bleed < ratio * exit_cost
    exit_confirm_ticks: int = 2  # Consecutive low-APR ticks before soft exit
    min_clean_streak: int = 2  # Consecutive eligible ticks before entry
    # Wall-clock spacing between streak increments: manual re-runs / worker restarts inside the
    # 4h cron window must not advance entry or exit gates (prevents minute-scale fee churn).
    min_streak_spacing_hours: float = 3.5
    min_hold_hours_before_soft_exit: float = 16.0  # soft funding-decay exits wait >= 16h after entry
    # Opportunity-cost hurdle: a slot must out-earn parking the same capital in HLP
    # (net_deposit_apr >= hlp_apr * hurdle_mult); otherwise skip the entry and its fees.
    require_hlp_hurdle: bool = True
    hlp_hurdle_mult: float = 1.0
    max_l2_slip_bps: float = 10.0
    min_exec_basis_bps: float = -12.0
    max_book_mark_divergence_bps: float = 15.0
    max_proxy_basis_bps: float = 120.0
    max_payback_hours: float = 168.0  # Max 7 days round-trip payback
    use_maker_fees: bool = True  # Realistic ALO execution (spot 4.0 + perp 1.5 = 5.5 bps one-way)
    spot_maker_fee_bps: float = 4.0
    perp_maker_fee_bps: float = 1.5
    spot_taker_fee_bps: float = 7.0
    perp_taker_fee_bps: float = 4.5
    allow_proxy_hedges: bool = True
    proxy_apr_discount_pct: float = 5.0  # Structural cross-issuer basis risk discount when proxy hedges enabled
    min_liq_distance_pct: float = 40.0  # Dynamic short-perp liquidation-distance floor (%)
    enforce_settlement_window: bool = False  # Defer new opens during :00..:10 post-settlement (True in live runner)
    allow_only_isolated: bool = False
    max_missing_ticks: int = 3
    max_tick_nav_jump_pct: float = 5.0  # Bounded NAV sanity guard (Neutral Trade circuit breaker)
    default_hlp_apr_pct: float = 12.0  # Fallback only if HLP API is momentarily unreachable
    # 7-day trailing funding persistence gate (blocks 1-day alt spikes like ZEC from trapping fees)
    require_7d_funding_stability: bool = False
    min_7d_median_apr_pct: float = 3.0
    min_7d_positive_share_pct: float = 60.0
    # Payback-tiered slot sizing: full slot when payback <= fast_payback_hours, scaled otherwise
    fast_payback_hours: float = 36.0
    slow_payback_slot_scale: float = 1.0
    high_conviction_slot_scale: float = 1.0  # > 1.0 boosts liquid non-proxy slots with >=20% APR & <=2 bps slip
    blacklisted_coins: tuple[str, ...] = ()
    enable_two_tier_exit_hysteresis: bool = False
    exit_ewma_apr_threshold: float = -5.0
    exit_ewma_half_life_hours: float = 12.0
    hysteresis_min_neg_hours: int = 3
    hysteresis_bleed_exit_cost_ratio: float = 0.35
    # Smart idle-cash HLP auto-sweep with instant hot margin buffer & 4-day lockup cap
    enable_idle_hlp_sweep: bool = False
    idle_sweep_hot_cash_share: float = 0.25
    idle_sweep_max_hlp_share: float = 0.45
    # Tier-based perp leverage (Neutral hlfundingarb style: conservative leverage on small/meme)
    use_tier_based_leverage: bool = False
    large_cap_perp_leverage: float = 2.0
    gold_rwa_perp_leverage: float = 2.0
    mid_cap_perp_leverage: float = 1.5
    small_meme_perp_leverage: float = 1.25
    # Active Pendle Boros fixed-rate lock switching
    enable_boros_fixed_lock: bool = True
    boros_lock_min_edge_apr_pct: float = 2.0
    boros_margin_share: float = 0.10
    boros_fee_drag_bps: float = 10.0
    use_dynamic_boros_ttm_hurdle: bool = False
    # Opt-in yield-bearing spot collateral (kHYPE/stHYPE/FEUSD)
    enable_yield_bearing_collateral: bool = False
    default_lst_collateral_apr_pct: float = 2.5
    # Opt-in Reverse Carry (short spot borrow + long perp when funding <= -entry_apr_pct)
    enable_reverse_carry: bool = False
    default_spot_borrow_apr_pct: float = 5.0
    min_roe_excess_over_reserve_apr_pct: float = 0.0
    tier0_lending_apr_pct: float = 5.79
    min_tick_interval_ms: int = 0  # 0 preserves hourly idempotency; >0 enables sub-hourly cadence

    @property
    def one_way_fee_bps(self) -> float:
        if self.use_maker_fees:
            return self.spot_maker_fee_bps + self.perp_maker_fee_bps
        return self.spot_taker_fee_bps + self.perp_taker_fee_bps

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_tier_perp_leverage(
    asset_tier: str,
    cfg: SpotPerpPaperConfig,
    *,
    max_leverage: int = 10,
) -> float:
    """Resolve conservative perp leverage by asset tier, capped by market max_leverage."""
    cap = max(1.0, float(max_leverage or 10))
    if not cfg.use_tier_based_leverage:
        return min(cap, max(1.0, float(cfg.target_perp_leverage)))
    t = str(asset_tier or "")
    if t == "Gold RWA":
        raw = cfg.gold_rwa_perp_leverage
    elif t == "Crypto - Large Cap":
        raw = cfg.large_cap_perp_leverage
    elif t == "Crypto - Mid Cap":
        raw = cfg.mid_cap_perp_leverage
    else:
        raw = cfg.small_meme_perp_leverage
    return min(cap, max(1.0, float(raw)))


def load_local_boros_fixed_rates(
    data_root: Path | None,
    *,
    now_ms: int | None = None,
    max_snapshot_age_ms: int = 24 * 3_600_000,
) -> dict[str, dict[str, Any]]:
    """Load actionable, non-stale Hyperliquid fixed-rate bids from local ``hl_boros/snapshot.json``."""
    if data_root is None:
        return {}
    snap_path = data_root / "hl_boros" / "snapshot.json"
    if not snap_path.is_file():
        return {}
    try:
        doc = json.loads(snap_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(doc, dict):
        return {}
    ref_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    obs_ms = int(_f(doc.get("observed_at_ms"), 0.0))
    if obs_ms > 0 and max_snapshot_age_ms > 0 and (ref_ms - obs_ms) > max_snapshot_age_ms:
        return {}
    markets = doc.get("markets")
    if not isinstance(markets, list):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for m in markets:
        if not isinstance(m, dict):
            continue
        if not m.get("is_hyperliquid") or m.get("is_spread_market") or not m.get("is_actionable", True):
            continue
        raw_mat = _f(m.get("maturity_ts", m.get("maturity_ms")), 0.0)
        if raw_mat > 0.0:
            mat_ms = int(raw_mat * 1000.0) if raw_mat < 1e12 else int(raw_mat)
            days = (mat_ms - ref_ms) / 86_400_000.0
        else:
            days = _f(m.get("days_to_maturity"), 0.0)
            mat_ms = (obs_ms if obs_ms > 0 else ref_ms) + int(days * 86_400_000.0)
            days = (mat_ms - ref_ms) / 86_400_000.0
        bid = m.get("best_bid_apr_pct")
        if days < 7.0 or bid is None:
            continue
        u = str(m.get("underlying") or "").upper()
        bid_f = float(bid)
        if not u:
            continue
        if u not in out or bid_f > float(out[u]["fixed_bid_apr_pct"]):
            out[u] = {
                "fixed_bid_apr_pct": round(bid_f, 2),
                "days_to_maturity": round(days, 2),
                "maturity_ms": mat_ms,
                "market_name": str(m.get("name") or u),
            }
    return out


# --------------------------------------------------------------------------- Live Readers & Scanner


def fetch_hlp_vault_summary(
    client: httpx.Client,
    *,
    vault_address: str = evm.HLP_VAULT_ADDRESS,
    info_url: str = HL_INFO_URL,
) -> tuple[float, float]:
    """Fetch live HLP parent vault ``(apr_pct, tvl_usd)`` with a single lightweight POST."""
    r = client.post(info_url, json={"type": "vaultDetails", "vaultAddress": vault_address})
    r.raise_for_status()
    vd = r.json() or {}
    if not isinstance(vd, dict):
        return 0.0, 0.0
    apr_pct = round(_f(vd.get("apr")) * 100.0, 2)
    tvl_usd = 0.0
    for p_name, p_data in vd.get("portfolio") or []:
        if p_name == "allTime":
            hist = (p_data or {}).get("accountValueHistory") or []
            if hist:
                tvl_usd = round(_f(hist[-1][1]), 2)
            break
    return apr_pct, tvl_usd


def fetch_boros_hl_fixed_rates(client: httpx.Client) -> dict[str, float]:
    """Optional lookup of live Pendle Boros fixed-bid APRs (%) by underlying for HL perps."""
    out: dict[str, float] = {}
    try:
        _, mkts = boros.fetch_boros_active_markets(client)
        for m in mkts:
            if not (
                m.is_hyperliquid
                and not m.is_spread_market
                and m.days_to_maturity >= 7.0
                and m.is_actionable
            ):
                continue
            if m.best_bid_apr_pct is None:
                continue
            u = m.underlying.upper()
            if u not in out or m.best_bid_apr_pct > out[u]:
                out[u] = round(float(m.best_bid_apr_pct), 2)
    except Exception:
        return {}
    return out


def fetch_matched_spot_perp_markets(
    client: httpx.Client,
    *,
    info_url: str = HL_INFO_URL,
    min_spot_vol_usd: float = 10_000.0,
    include_bases: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Fetch HyperCore USDC spot pairs matched cleanly via ``ctx['coin']`` to HyperCore perps.

    Note: ``spotMetaAndAssetCtxs`` universe and ctx lists are NOT index-aligned (ctxs include
    delisted/historical pairs), so matching MUST join on ``ctx['coin'] == u['name']``.
    Currently held ``include_bases`` bypass the ``min_spot_vol_usd`` and ``[0.90, 1.10]`` parity
    filters so depegged or illiquid open positions are accurately marked to market and closed.
    """
    held_bases = set(include_bases or set())
    held_upper = {b.upper() for b in held_bases}
    p_resp = client.post(info_url, json={"type": "metaAndAssetCtxs"})
    p_resp.raise_for_status()
    p_meta, p_ctxs = p_resp.json()
    perps: dict[str, dict[str, Any]] = {}
    for u, ctx in zip(p_meta.get("universe") or [], p_ctxs or [], strict=False):
        if u.get("isDelisted"):
            continue
        coin = str(u.get("name") or "").strip()
        mark = _f(ctx.get("markPx"))
        if not coin or mark <= 0:
            continue
        perps[coin] = {
            "coin": coin,
            "mark_px": mark,
            "oracle_px": _f(ctx.get("oraclePx")) if _f(ctx.get("oraclePx")) > 0 else mark,
            "funding_rate_h": _f(ctx.get("funding")),
            "day_vol_usd": _f(ctx.get("dayNtlVlm")),
            "oi_usd": _f(ctx.get("openInterest")) * mark,
            "only_isolated": bool(u.get("onlyIsolated", False))
            or str(u.get("marginMode") or "") in {"strictIsolated", "noCross", "onlyIsolated"},
            "max_leverage": int(u.get("maxLeverage") or 10),
        }

    s_resp = client.post(info_url, json={"type": "spotMetaAndAssetCtxs"})
    s_resp.raise_for_status()
    s_meta, s_ctxs = s_resp.json()
    tokens_by_idx = {int(t["index"]): t for t in (s_meta.get("tokens") or [])}
    univ_by_name = {str(u.get("name")): u for u in (s_meta.get("universe") or [])}

    # Keep the highest-volume USDC spot pair per underlying perp (prefer exact canonical bridge over proxy).
    best_by_perp: dict[str, dict[str, Any]] = {}
    for ctx in s_ctxs or []:
        pair_name = str(ctx.get("coin") or "")
        u = univ_by_name.get(pair_name)
        if not u:
            continue
        toks = u.get("tokens") or []
        if len(toks) < 2:
            continue
        t0 = tokens_by_idx.get(int(toks[0]), {})
        t1 = tokens_by_idx.get(int(toks[1]), {})
        quote = str(t1.get("name") or "").upper()
        if quote != "USDC":
            continue
        spot_tok = str(t0.get("name") or "").strip()
        spot_mid = _f(ctx.get("midPx")) if _f(ctx.get("midPx")) > 0 else _f(ctx.get("markPx"))
        spot_vol = _f(ctx.get("dayNtlVlm"))
        if not spot_tok or spot_mid <= 0:
            continue

        perp_cand = SPOT_TO_PERP_ALIASES.get(spot_tok, spot_tok)
        if perp_cand not in perps and spot_tok.startswith("U") and spot_tok[1:] in perps:
            perp_cand = spot_tok[1:]
        if perp_cand not in perps:
            continue

        is_held = perp_cand in held_bases or perp_cand.upper() in held_upper
        if not is_held and spot_vol < min_spot_vol_usd:
            continue

        p = perps[perp_cand]
        ratio = spot_mid / p["mark_px"]
        if not is_held and not (0.90 <= ratio <= 1.10):
            continue

        is_proxy = (spot_tok, perp_cand) in PROXY_HEDGE_PAIRS
        row = {
            "base_symbol": perp_cand,
            "spot_pair": pair_name,
            "spot_token": spot_tok,
            "quote_token": quote,
            "is_proxy_hedge": is_proxy,
            "spot_mid_px": spot_mid,
            "spot_day_vol_usd": spot_vol,
            "perp_mark_px": p["mark_px"],
            "perp_oracle_px": p["oracle_px"],
            "funding_rate_h": p["funding_rate_h"],
            "perp_day_vol_usd": p["day_vol_usd"],
            "perp_oi_usd": p["oi_usd"],
            "only_isolated": p["only_isolated"],
            "max_leverage": p["max_leverage"],
        }
        prev = best_by_perp.get(perp_cand)
        if prev is None or (prev["is_proxy_hedge"] and not is_proxy) or (
            prev["is_proxy_hedge"] == is_proxy and spot_vol > prev["spot_day_vol_usd"]
        ):
            best_by_perp[perp_cand] = row

    rows = list(best_by_perp.values())
    rows.sort(key=lambda r: (-r["spot_day_vol_usd"], r["base_symbol"]))
    return rows


def scan_spot_perp_opportunities(
    client: httpx.Client | None = None,
    *,
    cfg: SpotPerpPaperConfig = SpotPerpPaperConfig(),
    clip_usd: float | None = None,
    fetch_l2: bool = True,
    fetch_boros: bool = False,
    markets: list[dict[str, Any]] | None = None,
    book_fetcher: Any = None,
    hlp_summary: tuple[float, float] | None = None,
    include_bases: set[str] | None = None,
    info_url: str = HL_INFO_URL,
    now_ms: int | None = None,
) -> SpotPerpScanSnapshot:
    """Scan all matched HyperCore Spot+Perp pairs with L2 VWAP slippage, fees, and payback."""
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    obs_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lev = max(1.0, float(cfg.target_perp_leverage))
    cap_eff = lev / (lev + 1.0)
    target_clip = float(clip_usd if clip_usd is not None else cfg.slot_equity_usd * cap_eff)
    held_bases = set(include_bases or set())

    own_client = client is None and (markets is None or (fetch_l2 and book_fetcher is None) or hlp_summary is None)
    http_client = client or (httpx.Client(timeout=20.0) if own_client else None)
    try:
        if markets is None:
            assert http_client is not None
            raw_markets = fetch_matched_spot_perp_markets(
                http_client,
                info_url=info_url,
                min_spot_vol_usd=10_000.0,
                include_bases=held_bases,
            )
        else:
            raw_markets = list(markets)

        if hlp_summary is not None:
            hlp_apr, hlp_tvl = hlp_summary
        else:
            try:
                assert http_client is not None
                hlp_apr, hlp_tvl = fetch_hlp_vault_summary(http_client, info_url=info_url)
            except Exception:
                hlp_apr, hlp_tvl = cfg.default_hlp_apr_pct, 0.0

        boros_rates: dict[str, float] = {}
        if fetch_boros and http_client is not None:
            boros_rates = fetch_boros_hl_fixed_rates(http_client)

        def _default_book(coin_key: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
            assert http_client is not None
            return cds.fetch_dex_l2_book(http_client, "hyperliquid", coin_key, info_url=info_url)

        get_book = book_fetcher or _default_book
        one_way_fee = cfg.one_way_fee_bps
        rt_fee_bps = 2.0 * one_way_fee

        opps: list[SpotPerpOpportunity] = []
        for m in raw_markets:
            base = str(m["base_symbol"])
            spot_pair = str(m["spot_pair"])
            spot_tok = str(m["spot_token"])
            is_proxy = bool(m.get("is_proxy_hedge", False))
            only_iso = bool(m.get("only_isolated", False))
            spot_mid = float(m["spot_mid_px"])
            perp_mark = float(m["perp_mark_px"])
            perp_ora = float(m.get("perp_oracle_px", perp_mark))
            mark_basis_bps = round((perp_mark - spot_mid) / spot_mid * 1e4, 2) if spot_mid > 0 else 0.0
            fund_h = float(m["funding_rate_h"])
            fund_apr = round(fund_h * HOURS_PER_YEAR * 100.0, 2)
            is_reverse = bool(cfg.enable_reverse_carry and fund_apr <= -cfg.entry_apr_pct)
            direction = "reverse" if is_reverse else "forward"
            borrow_apr = float(cfg.default_spot_borrow_apr_pct) if is_reverse else 0.0
            dir_fund_apr = (-fund_apr - borrow_apr) if is_reverse else fund_apr
            spot_vol = float(m["spot_day_vol_usd"])
            perp_vol = float(m["perp_day_vol_usd"])
            perp_oi = float(m.get("perp_oi_usd", 0.0))

            entry_slip: float | None = None
            exec_basis: float | None = None
            book_mid_basis: float | None = None
            full_ok = False
            if fetch_l2 and (base in held_bases or spot_vol >= min(50_000.0, cfg.min_spot_vol_usd)):
                sb, sa = get_book(spot_pair)
                pb, pa = get_book(base)
                # Forward: short perp + buy spot -> short_hl=True. Reverse: long perp + sell spot -> short_hl=False.
                exec_basis, entry_slip, full_ok = cds.compute_executable_cross_dex_entry_bps(
                    pb, pa, sb, sa, short_hl=(not is_reverse), clip_usd=target_clip
                )
                book_mid_basis = cds.compute_book_mid_basis_bps(pb, pa, sb, sa, short_hl=(not is_reverse))

            # Effective round-trip hurdle (bps):
            # When exec_basis is observed, it ALREADY subtracts 1x entry_slip from mid basis, so add 1x eff_slip
            # for the exit leg and cap basis_credit at one_way_fee (<= 0 for proxy hedges).
            dir_mark_basis_bps = -mark_basis_bps if is_reverse else mark_basis_bps
            eff_exec_basis = (
                cds.credited_entry_basis_bps(exec_basis, dir_mark_basis_bps) if exec_basis is not None else None
            )
            eff_slip = float(entry_slip) if entry_slip is not None else 4.0
            if exec_basis is not None and eff_exec_basis is not None:
                basis_credit = min(max(float(eff_exec_basis), -50.0), one_way_fee)
                if is_proxy:
                    # Proxy hedge (e.g. XAUT0 spot vs PAXG perp): the cross-issuer basis is structural
                    # and does not converge, so a favorable entry basis is never credited to payback.
                    basis_credit = min(basis_credit, 0.0)
                net_hurdle_bps = max(rt_fee_bps + 1.0 * eff_slip - basis_credit, 1.0)
            else:
                net_hurdle_bps = max(rt_fee_bps + 2.0 * eff_slip, 1.0)
            hourly_bps = (dir_fund_apr / 100.0 / HOURS_PER_YEAR) * 1e4
            payback_h = round(net_hurdle_bps / hourly_bps, 1) if hourly_bps > 1e-6 else None

            reasons: list[str] = []
            if spot_vol < cfg.min_spot_vol_usd:
                reasons.append(f"spot_vol<${cfg.min_spot_vol_usd/1e3:.0f}k")
            if perp_vol < cfg.min_perp_vol_usd:
                reasons.append(f"perp_vol<${cfg.min_perp_vol_usd/1e6:.1f}M")
            if only_iso and not cfg.allow_only_isolated:
                reasons.append("onlyIsolated")
            if is_proxy and not cfg.allow_proxy_hedges:
                reasons.append("proxy_disabled")
            if is_proxy and abs(mark_basis_bps) > cfg.max_proxy_basis_bps:
                reasons.append(f"proxy_basis>{cfg.max_proxy_basis_bps:.0f}bps")
            if dir_fund_apr < cfg.entry_apr_pct:
                reasons.append(f"apr<{cfg.entry_apr_pct:.1f}%")
            if fetch_l2:
                if entry_slip is None or not full_ok:
                    reasons.append("thin_l2_book")
                elif entry_slip > cfg.max_l2_slip_bps:
                    reasons.append(f"l2_slip>{cfg.max_l2_slip_bps:.1f}bps")
                if eff_exec_basis is not None and eff_exec_basis < cfg.min_exec_basis_bps:
                    reasons.append(f"neg_basis<{cfg.min_exec_basis_bps:.0f}bps")
                if (
                    book_mid_basis is not None
                    and abs(book_mid_basis - dir_mark_basis_bps) > cfg.max_book_mark_divergence_bps
                ):
                    reasons.append(f"book_mark_div>{cfg.max_book_mark_divergence_bps:.0f}bps")
            if payback_h is None or payback_h > cfg.max_payback_hours:
                reasons.append(f"payback>{cfg.max_payback_hours:.0f}h")

            asset_tier = classify_asset_tier(base)
            max_lev_mkt = int(m.get("max_leverage", 10))
            eff_lev_opp = resolve_tier_perp_leverage(asset_tier, cfg, max_leverage=max_lev_mkt)
            opp_cap_eff = eff_lev_opp / (eff_lev_opp + 1.0)
            eff_fund_apr = dir_fund_apr - (cfg.proxy_apr_discount_pct if is_proxy else 0.0)
            net_dep_apr = round(max(0.0, eff_fund_apr) * opp_cap_eff, 2)
            opps.append(
                SpotPerpOpportunity(
                    base_symbol=base,
                    spot_pair=spot_pair,
                    spot_token=spot_tok,
                    quote_token=str(m.get("quote_token", "USDC")),
                    asset_tier=asset_tier,
                    is_proxy_hedge=is_proxy,
                    only_isolated=only_iso,
                    max_leverage=max_lev_mkt,
                    spot_mid_px=round(spot_mid, 6),
                    perp_mark_px=round(perp_mark, 6),
                    perp_oracle_px=round(perp_ora, 6),
                    mark_basis_bps=mark_basis_bps,
                    funding_rate_h=fund_h,
                    funding_apr_pct=fund_apr,
                    spot_day_vol_usd=round(spot_vol, 2),
                    perp_day_vol_usd=round(perp_vol, 2),
                    perp_oi_usd=round(perp_oi, 2),
                    entry_l2_slip_bps=entry_slip,
                    exec_basis_bps=exec_basis,
                    l2_full_fill_ok=full_ok,
                    one_way_fee_bps=round(one_way_fee, 2),
                    capital_efficiency_pct=round(opp_cap_eff * 100.0, 1),
                    net_deposit_apr_pct=net_dep_apr,
                    boros_fixed_apr_pct=boros_rates.get(base.upper()),
                    payback_hours=payback_h,
                    eligible=(len(reasons) == 0),
                    reject_reason=", ".join(reasons),
                    direction=direction,
                    borrow_apr_pct=borrow_apr,
                )
            )

        opps.sort(
            key=lambda o: (
                not o.eligible,
                o.is_proxy_hedge,
                -o.net_deposit_apr_pct,
                -(o.exec_basis_bps if o.exec_basis_bps is not None else -999.0),
                -o.spot_day_vol_usd,
            )
        )
        return SpotPerpScanSnapshot(
            observed_at_ms=ts_ms,
            observed_at_utc=obs_utc,
            hlp_apr_pct=hlp_apr,
            hlp_tvl_usd=hlp_tvl,
            clip_usd=round(target_clip, 2),
            target_perp_leverage=lev,
            use_maker_fees=cfg.use_maker_fees,
            opportunities=opps,
        )
    finally:
        if own_client and http_client is not None:
            http_client.close()


# --------------------------------------------------------------------------- 4h Paper Ledger Engine


def _load_or_init_state(state_path: Path, cfg: SpotPerpPaperConfig) -> dict[str, Any]:
    if state_path.is_file():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        st.setdefault("positions", {})
        st.setdefault("clean_streaks", {})
        st.setdefault("low_apr_streaks", {})
        st.setdefault("closed_positions_count", 0)
        st.setdefault("rebalances_count", 0)
        st.setdefault("nav_guard_triggers", 0)
        st.setdefault("last_risk_check_ms", 0)
        st.setdefault("gate_rejections", {})
        st.setdefault("recent_gate_rejections", [])
        return st
    hlp_init = round(cfg.starting_capital_usd * min(cfg.hlp_reserve_share, cfg.max_hlp_reserve_share), 2)
    return {
        "starting_capital_usd": cfg.starting_capital_usd,
        "equity_usd": cfg.starting_capital_usd,
        "share_price": 1.0,
        "return_pct": 0.0,
        "hlp_reserve_usd": hlp_init,
        "hlp_apr_pct": cfg.default_hlp_apr_pct,
        "free_cash_usd": round(cfg.starting_capital_usd - hlp_init, 2),
        "cum_funding_usd": 0.0,
        "cum_hlp_yield_usd": 0.0,
        "cum_basis_mtm_usd": 0.0,
        "cum_costs_usd": 0.0,
        "last_tick_ms": 0,
        "last_risk_check_ms": 0,
        "positions": {},
        "clean_streaks": {},
        "low_apr_streaks": {},
        "closed_positions_count": 0,
        "rebalances_count": 0,
        "nav_guard_triggers": 0,
        "gate_rejections": {},
        "recent_gate_rejections": [],
    }


def _PerpMMR(max_leverage: object) -> float:
    """Hyperliquid maintenance margin fraction: ``1 / (2 * max_leverage)`` (e.g. 40x -> 1.25%, 3x -> 16.67%)."""
    try:
        lev = float(max_leverage)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        lev = 10.0
    if not math.isfinite(lev) or lev < 1.0:
        lev = 10.0
    return 0.5 / lev


def fetch_settled_funding_sum(
    client: httpx.Client,
    coins: list[str] | set[str],
    start_ms: int,
    end_ms: int,
    *,
    info_url: str = HL_INFO_URL,
    max_window_hours: float | None = 24.0,
) -> dict[str, float]:
    """Sum realized hourly ``fundingHistory`` rates over ``[start_ms, end_ms]`` per perp coin.

    Capped at ``max_window_hours`` (default 24h) and fails closed (omits coin) if any pagination
    request fails HTTP != 200 so partial page-1 sums are never mistaken for complete windows.
    """
    out: dict[str, float] = {}
    eff_start = int(start_ms)
    if max_window_hours is not None and max_window_hours > 0:
        eff_start = max(eff_start, int(end_ms) - int(max_window_hours * 3_600_000) + 1)
    if end_ms < eff_start:
        return out
    for coin in sorted({str(c) for c in coins if c}):
        try:
            cursor = eff_start
            total_rate = 0.0
            valid = 0
            fetch_failed = False
            for _ in range(10):
                resp = client.post(
                    info_url,
                    json={"type": "fundingHistory", "coin": coin, "startTime": cursor, "endTime": int(end_ms)},
                )
                if resp.status_code != 200:
                    fetch_failed = True
                    break
                rows = resp.json()
                if not isinstance(rows, list):
                    fetch_failed = True
                    break
                if not rows:
                    break
                max_t = cursor
                for item in rows:
                    if not isinstance(item, dict) or "fundingRate" not in item:
                        continue
                    t = int(_f(item.get("time"), -1))
                    if cursor <= t <= end_ms:
                        total_rate += _f(item.get("fundingRate"), 0.0)
                        valid += 1
                    if t > max_t:
                        max_t = t
                if len(rows) < 500 or max_t <= cursor or max_t >= end_ms:
                    break
                cursor = max_t + 1
            if valid > 0 and not fetch_failed:
                out[coin] = total_rate
        except Exception:
            continue
    return out


def fetch_7d_funding_stability(
    client: httpx.Client,
    coin: str,
    end_ms: int,
    *,
    info_url: str = HL_INFO_URL,
    lookback_hours: int = 168,
) -> tuple[float, float] | None:
    """Return ``(median_apr_pct, positive_share_pct)`` over trailing ``lookback_hours`` settlements."""
    start_ms = int(end_ms) - int(lookback_hours * 3_600_000)
    rates: list[float] = []
    cursor = max(0, start_ms)
    try:
        for _ in range(4):
            resp = client.post(
                info_url,
                json={"type": "fundingHistory", "coin": str(coin), "startTime": cursor, "endTime": int(end_ms)},
            )
            if resp.status_code != 200:
                return None
            rows = resp.json()
            if not isinstance(rows, list) or not rows:
                break
            max_t = cursor
            for item in rows:
                if not isinstance(item, dict) or "fundingRate" not in item:
                    continue
                t = int(_f(item.get("time"), -1))
                if start_ms <= t <= end_ms:
                    rates.append(_f(item.get("fundingRate"), 0.0))
                if t > max_t:
                    max_t = t
            if len(rows) < 500 or max_t <= cursor or max_t >= end_ms:
                break
            cursor = max_t + 1
    except Exception:
        return None
    if len(rates) < 24:
        return None
    arr = sorted(rates)
    mid = len(arr) // 2
    med_h = arr[mid] if len(arr) % 2 == 1 else 0.5 * (arr[mid - 1] + arr[mid])
    med_apr = round(med_h * HOURS_PER_YEAR * 100.0, 2)
    pos_pct = round(sum(1 for r in arr if r > 0.0) / len(arr) * 100.0, 1)
    return med_apr, pos_pct


def _compute_30d_leverage_stats(ticks_path: Path, current_leverage: float, now_ms: int) -> tuple[float, float]:
    """Compute Neutral-style ``(leverage_30d_avg, leverage_30d_max)`` from persisted tick history."""
    vals = [current_leverage]
    if ticks_path.is_file():
        try:
            df = pd.read_parquet(ticks_path)
            if not df.empty and "gross_leverage" in df.columns and "tick_ms" in df.columns:
                if "nav_guard_triggered" in df.columns:
                    ng = df["nav_guard_triggered"].map(lambda v: bool(v) if pd.notna(v) else False)
                    if (~ng).any():
                        df = df[~ng]
                cutoff = now_ms - 30 * 24 * 3_600_000
                recent = df[df["tick_ms"] >= cutoff]["gross_leverage"].dropna().astype(float).tolist()
                vals = recent + [current_leverage]
        except Exception:
            pass
    avg_lev = sum(vals) / len(vals)
    max_lev = max(vals)
    return round(avg_lev, 3), round(max_lev, 3)


def is_good_settlement_entry_window(now_utc: datetime | int | float | None = None) -> bool:
    """Return False during :00..:10 post-settlement whipsaw window; prefer :45..:59."""
    if now_utc is None:
        dt = datetime.now(tz=timezone.utc)
    elif isinstance(now_utc, (int, float)):
        val = float(now_utc)
        if val > 1e12:
            val /= 1000.0
        dt = datetime.fromtimestamp(val, tz=timezone.utc)
    else:
        dt = now_utc.astimezone(timezone.utc) if now_utc.tzinfo else now_utc.replace(tzinfo=timezone.utc)
    return dt.minute > 10


def _extract_upside_squeeze_coins(liq_signals: dict[str, Any] | None) -> set[str]:
    """Extract coins with active ``upside_squeeze`` or short-liq cluster within 15% upside."""
    out: set[str] = set()
    if not isinstance(liq_signals, dict):
        return out

    def _check_entry(coin: str, item: Any) -> None:
        c = str(coin or "").upper()
        if not c:
            return
        if isinstance(item, str):
            if item == "upside_squeeze":
                out.add(c)
            return
        if not isinstance(item, dict):
            return
        if str(item.get("regime") or "").lower() == "upside_squeeze":
            out.add(c)
            return
        mark_px = _f(item.get("mark_px") or item.get("mark_price"))
        liq_px = _f(item.get("nearest_short_liq_px"))
        if mark_px > 0 and liq_px > mark_px and ((liq_px - mark_px) / mark_px) <= 0.15:
            out.add(c)
            return
        dist_pct = item.get("short_liq_dist_pct")
        if dist_pct is not None and 0.0 < _f(dist_pct) <= 15.0:
            out.add(c)

    clusters = liq_signals.get("clusters")
    if isinstance(clusters, list):
        for cl in clusters:
            if isinstance(cl, dict):
                _check_entry(str(cl.get("coin") or cl.get("base_symbol") or ""), cl)

    signals = liq_signals.get("signals")
    if isinstance(signals, dict):
        for k, v in signals.items():
            _check_entry(k, v)

    for k, v in liq_signals.items():
        if k in ("clusters", "signals", "ts_ms", "observed_at_utc", "summary", "meta"):
            continue
        _check_entry(k, v)
    return out


def run_spot_perp_paper_tick(
    client: httpx.Client | None = None,
    *,
    state_dir: Path,
    cfg: SpotPerpPaperConfig = SpotPerpPaperConfig(),
    now_ms: int | None = None,
    markets: list[dict[str, Any]] | None = None,
    book_fetcher: Any = None,
    hlp_summary: tuple[float, float] | None = None,
    boros_rates: dict[str, dict[str, Any]] | None = None,
    liq_signals: dict[str, Any] | None = None,
    exit_only: bool = False,
    data_root: Path | None = None,
    info_url: str = HL_INFO_URL,
) -> dict[str, Any]:
    """Run one idempotent single-venue HyperCore Spot+Perp + 10% HLP paper tick."""
    squeeze_coins = _extract_upside_squeeze_coins(liq_signals)
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    obs_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
    ticks_path = state_dir / "ticks.parquet"
    trades_path = state_dir / "trades.parquet"
    state = _load_or_init_state(state_path, cfg)

    prev_ms = int(state.get("last_tick_ms", 0) or 0)
    prev_risk_ms = int(state.get("last_risk_check_ms", 0) or 0)
    last_clamped_ms = int(state.get("last_clamped_ms", 0) or 0)
    if exit_only:
        same_prev_hour = prev_risk_ms > 0 and (ts_ms <= prev_risk_ms or (ts_ms - prev_risk_ms) < 600_000)
        same_clamped_hour = (
            bool(state.get("nav_guard_pending_ms"))
            and last_clamped_ms > 0
            and (ts_ms <= last_clamped_ms or (ts_ms - last_clamped_ms) < 600_000)
        )
    elif int(cfg.min_tick_interval_ms) > 0:
        min_iv = int(cfg.min_tick_interval_ms)
        same_prev_hour = prev_ms > 0 and (ts_ms <= prev_ms or (ts_ms - prev_ms) < min_iv)
        same_clamped_hour = (
            bool(state.get("nav_guard_pending_ms"))
            and last_clamped_ms > 0
            and (ts_ms <= last_clamped_ms or (ts_ms - last_clamped_ms) < min_iv)
        )
    else:
        same_prev_hour = prev_ms > 0 and (
            ts_ms <= prev_ms
            or (ts_ms // 3_600_000) == (prev_ms // 3_600_000)
            or (ts_ms - prev_ms) < 60_000
        )
        same_clamped_hour = (
            bool(state.get("nav_guard_pending_ms"))
            and last_clamped_ms > 0
            and (
                ts_ms <= last_clamped_ms
                or (ts_ms // 3_600_000) == (last_clamped_ms // 3_600_000)
                or (ts_ms - last_clamped_ms) < 60_000
            )
        )
    if same_prev_hour or same_clamped_hour:
        return {
            "status": "duplicate_hour_skipped",
            "state": state,
            "scan": {},
            "trades_this_tick": [],
        }

    own_client = client is None and (markets is None or book_fetcher is None or hlp_summary is None)
    http_client = client or (httpx.Client(timeout=20.0) if own_client else None)
    try:
        held_bases = set((state.get("positions") or {}).keys())
        scan = scan_spot_perp_opportunities(
            http_client,
            cfg=cfg,
            fetch_l2=True,
            fetch_boros=False,
            markets=markets,
            book_fetcher=book_fetcher,
            hlp_summary=hlp_summary,
            include_bases=held_bases,
            info_url=info_url,
            now_ms=ts_ms,
        )

        def _default_book(coin_key: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
            assert http_client is not None
            return cds.fetch_dex_l2_book(http_client, "hyperliquid", coin_key, info_url=info_url)

        get_book = book_fetcher or _default_book
        by_base: dict[str, SpotPerpOpportunity] = {o.base_symbol: o for o in scan.opportunities}

        prev_ms = int(state.get("last_tick_ms", 0))
        dt_cap_h = 168.0 if state.get("nav_guard_pending_ms") else 24.0
        dt_hours = max(0.0, min(dt_cap_h, (ts_ms - prev_ms) / 3_600_000.0)) if prev_ms > 0 else 0.0
        prev_hlp_ms = int(state.get("last_hlp_accrual_ms", 0) or prev_ms)
        hlp_dt_hours = max(0.0, min(dt_cap_h, (ts_ms - prev_hlp_ms) / 3_600_000.0)) if prev_hlp_ms > 0 else 0.0
        prev_equity = float(state.get("equity_usd", cfg.starting_capital_usd))

        positions: dict[str, dict[str, Any]] = state.get("positions") or {}
        low_apr_streaks: dict[str, Any] = state.get("low_apr_streaks") or {}
        trade_rows: list[dict[str, Any]] = []

        tick_funding_usd = 0.0
        tick_basis_mtm_usd = 0.0
        tick_collateral_yield_usd = 0.0
        tick_costs_usd = 0.0
        nav_guard_triggered = False
        nav_guard_reason = ""

        # 1. Accrue HLP 10% reserve yield
        hlp_apr = scan.hlp_apr_pct if scan.hlp_apr_pct != 0.0 else float(state.get("hlp_apr_pct", cfg.default_hlp_apr_pct))
        hlp_usd_prev = float(state.get("hlp_reserve_usd", 0.0))
        free_cash_prev = float(state.get("free_cash_usd", 0.0))
        free_cash = free_cash_prev
        positions_backup = {k: dict(v) for k, v in positions.items()}
        hlp_usd = hlp_usd_prev
        tick_hlp_usd = hlp_usd * (hlp_apr / 100.0 / HOURS_PER_YEAR) * hlp_dt_hours if hlp_dt_hours > 0 else 0.0
        hlp_usd = round(hlp_usd + tick_hlp_usd, 4)

        # 2. Mark-to-market open positions (delta-neutral spot + short perp) & accrue settled hourly funding
        # Per-position accrual clock: a position skipped on an earlier tick (missing quote) keeps its
        # own ``last_accrual_ms``, so its settled-funding window starts where it last accrued.
        pos_start_ms = {base: pc.position_accrual_start_ms(pos, prev_ms) for base, pos in positions.items()}
        settled_rates: dict[Any, float] = {}
        cap_window_ms = int(dt_cap_h * 3_600_000)
        if prev_ms > 0 and positions and markets is None and http_client is not None:
            by_start: dict[int, list[str]] = {}
            for base, start in pos_start_ms.items():
                eff_s = max(start, ts_ms - cap_window_ms) if dt_cap_h > 0 else start
                if eff_s > 0 and (ts_ms // 3_600_000) - (eff_s // 3_600_000) > 0:
                    by_start.setdefault(eff_s, []).append(base)
            for start, bases in by_start.items():
                fetched = fetch_settled_funding_sum(
                    http_client, bases, start + 1, ts_ms, info_url=info_url, max_window_hours=dt_cap_h
                )
                for b_sym, r_val in fetched.items():
                    settled_rates[(start, b_sym)] = r_val
                    settled_rates[b_sym] = r_val

        for base, pos in list(positions.items()):
            opp = by_base.get(base)
            if opp is None:
                if prev_ms > 0:
                    opened_ms_raw = int(pos.get("opened_ms") or 0)
                    if opened_ms_raw > 0:
                        pos["hours_held"] = round(max(float(pos.get("hours_held", 0.0)), max(0.0, (ts_ms - opened_ms_raw) / 3_600_000.0)), 2)
                    else:
                        pos["hours_held"] = round(float(pos.get("hours_held", 0.0)) + dt_hours, 2)
                continue
            qty = float(pos["qty"])
            prev_spot = float(pos["last_spot_px"])
            prev_perp = float(pos["last_perp_px"])
            cur_spot = opp.spot_mid_px
            cur_perp = opp.perp_mark_px

            is_rev = pos.get("direction") == "reverse"
            if is_rev:
                # Reverse carry: short spot borrow (-qty); long perp (+qty)
                spot_pnl = qty * (prev_spot - cur_spot)
                perp_pnl = qty * (cur_perp - prev_perp)
            else:
                # Forward carry: spot leg is long (+qty); perp leg is short (-qty)
                spot_pnl = qty * (cur_spot - prev_spot)
                perp_pnl = qty * (prev_perp - cur_perp)
            basis_pnl = spot_pnl + perp_pnl
            perp_notional = qty * cur_perp
            spot_notional = qty * cur_spot
            p_start = pos_start_ms.get(base, prev_ms)
            eff_p_start = max(p_start, ts_ms - cap_window_ms) if dt_cap_h > 0 else p_start
            # Same cap as the global clock (168h while a NAV-guard confirmation is pending).
            pos_dt_hours = max(0.0, min(dt_cap_h, (ts_ms - p_start) / 3_600_000.0)) if p_start > 0 else dt_hours
            pos_settlements = (ts_ms // 3_600_000) - (p_start // 3_600_000) if p_start > 0 else 0
            pos["last_accrual_ms"] = ts_ms
            settled_r = settled_rates.get((eff_p_start, base), settled_rates.get(base))
            eff_boros = (
                boros_rates
                if boros_rates is not None
                else (
                    load_local_boros_fixed_rates(data_root or state_dir.parent, now_ms=ts_ms)
                    if cfg.enable_boros_fixed_lock
                    else {}
                )
            )
            pos_is_boros = (
                cfg.enable_boros_fixed_lock
                and pos.get("rate_mode") == "boros_fixed"
                and ts_ms < int(pos.get("boros_maturity_ms") or 0)
                and _f(pos.get("boros_locked_apr_pct")) > 0.0
            )
            fund_sign = -1.0 if is_rev else 1.0
            if pos_is_boros:
                locked_rate_h = _f(pos.get("boros_locked_apr_pct")) / 100.0 / HOURS_PER_YEAR
                fund_pnl = perp_notional * locked_rate_h * pos_dt_hours
            elif prev_ms > 0 and markets is None and pos_settlements == 0:
                # Sub-hour re-run with zero `:00` settlements crossed accrues zero settled funding.
                fund_pnl = 0.0
            elif settled_r is not None:
                fund_pnl = fund_sign * perp_notional * float(settled_r)
            else:
                fund_pnl = fund_sign * perp_notional * opp.funding_rate_h * pos_dt_hours

            borrow_fee_usd = 0.0
            if is_rev and pos_dt_hours > 0.0:
                b_apr = float(pos.get("borrow_apr_pct", cfg.default_spot_borrow_apr_pct))
                borrow_fee_usd = spot_notional * (b_apr / 100.0 / HOURS_PER_YEAR) * pos_dt_hours
                free_cash = round(free_cash - borrow_fee_usd, 4)
                pos["cum_borrow_usd"] = round(float(pos.get("cum_borrow_usd", 0.0)) + borrow_fee_usd, 4)
                pos["cum_cost_usd"] = round(float(pos.get("cum_cost_usd", 0.0)) + borrow_fee_usd, 4)
                tick_costs_usd += borrow_fee_usd

            # Evaluate switching floating position to Boros fixed-rate lock (funding collateral from free_cash)
            if (
                cfg.enable_boros_fixed_lock
                and not is_rev
                and not pos_is_boros
                and base.upper() in eff_boros
            ):
                b_info = eff_boros[base.upper()]
                b_bid = _f(b_info.get("fixed_bid_apr_pct"))
                b_mat_ms = int(b_info.get("maturity_ms") or 0)
                b_days = (
                    (b_mat_ms - ts_ms) / 86_400_000.0
                    if b_mat_ms > ts_ms
                    else max(7.0, _f(b_info.get("days_to_maturity"), 28.0))
                )
                fee_drag_apr = (cfg.boros_fee_drag_bps / 100.0) * (365.0 / max(b_days, 7.0))
                net_coupon_apr = b_bid - fee_drag_apr
                # Capital-efficiency hurdle penalizes extra Boros collateral for comparison only;
                # locked coupon itself is NOT hair-cut twice since req_boros_margin is deducted from free_cash.
                eff_fixed = net_coupon_apr / (1.0 + max(0.0, cfg.boros_margin_share))
                req_boros_margin = round(perp_notional * cfg.boros_margin_share, 2)
                eff_boros_hurdle_hold = (
                    boros.compute_boros_ttm_lock_hurdle_apr(
                        b_days,
                        base_edge_apr_pct=cfg.boros_lock_min_edge_apr_pct,
                        boros_fee_bps=cfg.boros_fee_drag_bps,
                    )
                    if cfg.use_dynamic_boros_ttm_hurdle
                    else cfg.boros_lock_min_edge_apr_pct
                )
                if (
                    b_days >= 7.0
                    and eff_fixed - opp.funding_apr_pct >= eff_boros_hurdle_hold
                    and free_cash - req_boros_margin >= prev_equity * cfg.min_cash_buffer_share
                ):
                    free_cash = round(free_cash - req_boros_margin, 4)
                    pos["rate_mode"] = "boros_fixed"
                    pos["boros_locked_apr_pct"] = round(net_coupon_apr, 2)
                    pos["boros_maturity_ms"] = b_mat_ms if b_mat_ms > ts_ms else ts_ms + int(b_days * 86_400_000)
                    pos["boros_margin_usd"] = req_boros_margin
                elif pos.get("rate_mode") == "boros_fixed":
                    released_bm = float(pos.get("boros_margin_usd") or 0.0)
                    if released_bm > 0:
                        free_cash = round(free_cash + released_bm, 4)
                    pos["rate_mode"] = "floating"
                    pos["boros_margin_usd"] = 0.0
            elif not pos_is_boros and pos.get("rate_mode") == "boros_fixed":
                released_bm = float(pos.get("boros_margin_usd") or 0.0)
                if released_bm > 0:
                    free_cash = round(free_cash + released_bm, 4)
                pos["rate_mode"] = "floating"
                pos["boros_margin_usd"] = 0.0

            # Update perp margin with unrealized perp PnL + funding accrued on perp account
            raw_perp_margin = float(pos["perp_margin_usd"]) + perp_pnl + fund_pnl
            if bool(pos.get("only_isolated", False)) and raw_perp_margin < 0.0:
                # Isolated perp limited liability: loss on the isolated perp leg cannot exceed posted margin.
                perp_pnl = -float(pos["perp_margin_usd"]) - fund_pnl
                basis_pnl = spot_pnl + perp_pnl
                perp_margin = 0.0
            else:
                perp_margin = raw_perp_margin
            max_lev = int(pos.get("max_leverage") or opp.max_leverage or 10)
            pos["max_leverage"] = max_lev
            mmr = _PerpMMR(max_lev)

            pos["last_spot_px"] = cur_spot
            pos["last_perp_px"] = cur_perp
            pos["spot_notional_usd"] = round(spot_notional, 4)
            pos["perp_notional_usd"] = round(perp_notional, 4)
            pos["perp_margin_usd"] = round(perp_margin, 4)
            pos["effective_perp_leverage"] = round(perp_notional / max(perp_margin, 1.0), 3)
            pos["perp_liq_distance_pct"] = round(
                max(0.0, (perp_margin / max(perp_notional, 1.0) - mmr) / (1.0 + mmr) * 100.0), 2
            )
            pos["hours_held"] = round(float(pos.get("hours_held", 0.0)) + pos_dt_hours, 2)
            pos["live_funding_apr_pct"] = opp.funding_apr_pct
            pos["live_mark_basis_bps"] = opp.mark_basis_bps
            pos["cum_funding_usd"] = round(float(pos.get("cum_funding_usd", 0.0)) + fund_pnl, 4)
            pos["cum_basis_mtm_usd"] = round(float(pos.get("cum_basis_mtm_usd", 0.0)) + basis_pnl, 4)
            if cfg.enable_yield_bearing_collateral and base in ("HYPE", "FEUSD") and pos_dt_hours > 0.0:
                ys_doc = None
                ys_path = (data_root or state_dir.parent) / "hl_hyperevm_yield_stack" / "snapshot.json"
                if ys_path.is_file():
                    try:
                        ys_doc = json.loads(ys_path.read_text(encoding="utf-8"))
                    except Exception:
                        ys_doc = None
                ys_in = (ys_doc or {}).get("inputs") if isinstance(ys_doc, dict) else {}
                if base == "HYPE":
                    col_apr = max(
                        _f((ys_in or {}).get("khype_apy_pct")),
                        _f((ys_in or {}).get("sthype_apy_pct")),
                        cfg.default_lst_collateral_apr_pct,
                    )
                else:
                    col_apr = max(_f((ys_in or {}).get("morpho_feusd_apy_pct")), cfg.default_lst_collateral_apr_pct)
                col_yield = spot_notional * (col_apr / 100.0 / HOURS_PER_YEAR) * pos_dt_hours
                free_cash = round(free_cash + col_yield, 4)
                pos["collateral_apr_pct"] = round(col_apr, 2)
                pos["cum_collateral_yield_usd"] = round(float(pos.get("cum_collateral_yield_usd", 0.0)) + col_yield, 4)
                tick_collateral_yield_usd += col_yield
            elif not cfg.enable_yield_bearing_collateral and "collateral_apr_pct" in pos:
                pos["collateral_apr_pct"] = 0.0

            cum_col_usd = float(pos.get("cum_collateral_yield_usd", 0.0))
            gross_pos_carry = pos["cum_funding_usd"] + pos["cum_basis_mtm_usd"] + cum_col_usd
            pos["net_pnl_usd"] = round(
                gross_pos_carry - float(pos.get("cum_cost_usd", 0.0)),
                4,
            )
            update_position_excursion(pos, notional_usd=perp_notional, pnl_usd=pos["net_pnl_usd"])
            est_rt_cost = float(pos.get("entry_cost_usd", 0.0)) + perp_notional * (
                cfg.one_way_fee_bps + float(pos.get("entry_l2_slip_bps", 3.0))
            ) / 1e4
            pos["payback_achieved"] = bool(
                (gross_pos_carry - float(pos.get("cum_borrow_usd", 0.0))) >= est_rt_cost
            )

            tick_funding_usd += fund_pnl
            tick_basis_mtm_usd += basis_pnl

        # 2b. Bounded NAV Sanity Guard (Neutral Trade circuit breaker). A jump is clamped once; if
        # it persists on a tick >= NAV_GUARD_CONFIRM_MS later it is accepted as genuine. A clamped
        # tick keeps ``last_tick_ms`` so the confirming tick re-accrues funding/HLP/basis over the
        # whole interval (nothing is lost and the ledger cannot freeze forever).
        raw_tick_pnl = tick_funding_usd + tick_basis_mtm_usd + tick_hlp_usd + tick_collateral_yield_usd
        raw_ret_pct = (raw_tick_pnl / prev_equity * 100.0) if prev_equity > 0 else 0.0
        pending_raw = state.get("nav_guard_pending_ms")
        nav_guard_pending: int | None = int(pending_raw) if pending_raw else None
        pending_ret_raw = state.get("nav_guard_pending_ret_pct")
        nav_guard_pending_ret: float | None = float(pending_ret_raw) if pending_ret_raw is not None else None
        jump_exceeded = (
            prev_equity > 0
            and cfg.max_tick_nav_jump_pct > 0.0
            and abs(raw_ret_pct) > cfg.max_tick_nav_jump_pct
        )
        if jump_exceeded and nav_guard_pending is not None and ts_ms - nav_guard_pending >= NAV_GUARD_CONFIRM_MS:
            confirmed = nav_guard_pending_ret is None or (
                (raw_ret_pct * nav_guard_pending_ret) > 0.0
                and abs(raw_ret_pct - nav_guard_pending_ret)
                <= max(cfg.max_tick_nav_jump_pct, 0.5 * abs(nav_guard_pending_ret))
            )
            if confirmed:
                nav_guard_reason = (
                    f"Tick NAV jump {raw_ret_pct:+.2f}% persisted since the clamped tick; "
                    "accepted as genuine"
                )
                nav_guard_pending = None
                nav_guard_pending_ret = None
                jump_exceeded = False
            else:
                nav_guard_pending = ts_ms
                nav_guard_pending_ret = round(raw_ret_pct, 6)
        elif not jump_exceeded:
            nav_guard_pending = None
            nav_guard_pending_ret = None
        if jump_exceeded:
            if nav_guard_pending is None:
                nav_guard_pending = ts_ms
            if nav_guard_pending_ret is None:
                nav_guard_pending_ret = round(raw_ret_pct, 6)
            nav_guard_triggered = True
            nav_guard_reason = (
                f"Tick NAV jump {raw_ret_pct:+.2f}% exceeded "
                f"+/-{cfg.max_tick_nav_jump_pct:.1f}% guard; pausing entries & clamping MTM"
            )
            state["nav_guard_triggers"] = int(state.get("nav_guard_triggers", 0)) + 1
            # Revert anomalous tick MTM to protect equity ledger integrity
            positions = positions_backup
            hlp_usd = hlp_usd_prev
            free_cash = free_cash_prev
            tick_funding_usd = 0.0
            tick_basis_mtm_usd = 0.0
            tick_hlp_usd = 0.0
            tick_collateral_yield_usd = 0.0

        _write_json_atomic(state_dir / "snapshot.json", scan.to_dict())

        # 3. Auto-rebalance perp margin if a sharp rally erodes short-perp margin beyond max_perp_leverage,
        # but NEVER resurrect an already-liquidated position (check maintenance margin BEFORE MARGIN_TOPUP).
        if not nav_guard_triggered:
            for base, pos in list(positions.items()):
                mmr_pre = _PerpMMR(pos.get("max_leverage", 10))
                if (
                    float(pos.get("perp_margin_usd", 0.0)) <= float(pos.get("perp_notional_usd", 0.0)) * mmr_pre
                    or float(pos.get("perp_liq_distance_pct", 100.0)) <= 0.0
                ):
                    # Already breached maintenance margin -> let Step 4 liquidate rather than rescuing post-hoc.
                    continue
                eff_lev = float(pos.get("effective_perp_leverage", 0.0))
                liq_dist = float(pos.get("perp_liq_distance_pct", 100.0))
                is_squeeze = base.upper() in squeeze_coins
                req_min_liq_dist = 50.0 if is_squeeze else float(cfg.min_liq_distance_pct)
                eff_max_lev = min(cfg.max_perp_leverage, 1.25) if is_squeeze else cfg.max_perp_leverage
                if eff_lev > eff_max_lev or liq_dist < req_min_liq_dist:
                    perp_ntl = float(pos["perp_notional_usd"])
                    target_lev = resolve_tier_perp_leverage(
                        str(pos.get("asset_tier") or "Crypto - Small/Meme"),
                        cfg,
                        max_leverage=int(pos.get("max_leverage") or 10),
                    )
                    if is_squeeze:
                        target_lev = min(target_lev, 1.25)
                    min_margin_for_liq = perp_ntl * (mmr_pre + (req_min_liq_dist / 100.0) * (1.0 + mmr_pre))
                    target_margin = max(perp_ntl / max(target_lev, 1.0), min_margin_for_liq)
                    shortfall = max(0.0, target_margin - float(pos["perp_margin_usd"]))
                    topup = min(shortfall, max(0.0, free_cash))
                    reason_tag = (
                        "upside_squeeze_50pct_floor"
                        if is_squeeze
                        else (
                            f"liq_dist<{req_min_liq_dist:.0f}%"
                            if liq_dist < req_min_liq_dist
                            else f"perp_lev>{eff_max_lev:.1f}x"
                        )
                    )
                    if topup > 1.0:
                        pos["perp_margin_usd"] = round(float(pos["perp_margin_usd"]) + topup, 4)
                        free_cash = round(free_cash - topup, 4)
                        pos["effective_perp_leverage"] = round(perp_ntl / max(pos["perp_margin_usd"], 1.0), 3)
                        pos["perp_liq_distance_pct"] = round(
                            max(0.0, (pos["perp_margin_usd"] / max(perp_ntl, 1.0) - mmr_pre) / (1.0 + mmr_pre) * 100.0),
                            2,
                        )
                        state["rebalances_count"] = int(state.get("rebalances_count", 0)) + 1
                        trade_rows.append(
                            {
                                "tick_ms": ts_ms,
                                "observed_at_utc": obs_utc,
                                "action": "MARGIN_TOPUP",
                                "base_symbol": base,
                                "spot_pair": pos["spot_pair"],
                                "notional_usd": round(topup, 2),
                                "funding_apr_pct": pos.get("live_funding_apr_pct", 0.0),
                                "cost_usd": 0.0,
                                "reason": reason_tag,
                            }
                        )
                    # If free cash was insufficient to restore the liquidation-distance floor, deleverage proportionally
                    if float(pos.get("perp_liq_distance_pct", 100.0)) + 1e-6 < req_min_liq_dist and min_margin_for_liq > 0:
                        cur_margin = float(pos["perp_margin_usd"])
                        req_ratio = mmr_pre + (req_min_liq_dist / 100.0) * (1.0 + mmr_pre)
                        new_perp_ntl = cur_margin / max(req_ratio, 1e-6)
                        scale = new_perp_ntl / max(perp_ntl, 1.0)
                        if 0.0 < scale < 0.999:
                            spot_ntl_old = float(pos["spot_notional_usd"])
                            new_spot_ntl = round(spot_ntl_old * scale, 4)
                            new_perp_ntl_r = round(new_perp_ntl, 4)
                            reduce_ntl = perp_ntl - new_perp_ntl_r
                            exit_cost = reduce_ntl * (cfg.one_way_fee_bps + 3.0) / 1e4
                            freed_spot = max(0.0, spot_ntl_old - new_spot_ntl - exit_cost)
                            pos["qty"] = float(pos["qty"]) * scale
                            pos["spot_notional_usd"] = new_spot_ntl
                            pos["perp_notional_usd"] = new_perp_ntl_r
                            pos["cum_cost_usd"] = round(float(pos.get("cum_cost_usd", 0.0)) + exit_cost, 4)
                            pos["effective_perp_leverage"] = round(new_perp_ntl_r / max(cur_margin, 1.0), 3)
                            pos["perp_liq_distance_pct"] = round(
                                max(0.0, (cur_margin / max(new_perp_ntl_r, 1.0) - mmr_pre) / (1.0 + mmr_pre) * 100.0),
                                2,
                            )
                            tick_costs_usd += exit_cost
                            free_cash = round(free_cash + freed_spot, 4)
                            state["rebalances_count"] = int(state.get("rebalances_count", 0)) + 1
                            trade_rows.append(
                                {
                                    "tick_ms": ts_ms,
                                    "observed_at_utc": obs_utc,
                                    "action": "DELEVERAGE",
                                    "base_symbol": base,
                                    "spot_pair": pos["spot_pair"],
                                    "notional_usd": round(reduce_ntl, 2),
                                    "funding_apr_pct": pos.get("live_funding_apr_pct", 0.0),
                                    "cost_usd": round(exit_cost, 2),
                                    "reason": f"deleverage_{reason_tag}",
                                }
                            )

        # 4. Evaluate exits: short-perp liquidation, funding flip/decay, proxy basis dislocation, or missing market
        closed_this_tick: set[str] = set()
        if not nav_guard_triggered:
            market_online = bool(by_base)
            eff_max_hlp_share_exit = (
                max(cfg.hlp_reserve_share, cfg.idle_sweep_max_hlp_share)
                if cfg.enable_idle_hlp_sweep
                else cfg.max_hlp_reserve_share
            )
            cur_eq_exit = (
                sum(
                    float(p["spot_notional_usd"])
                    + float(p["perp_margin_usd"])
                    + float(p.get("boros_margin_usd") or 0.0)
                    for p in positions.values()
                )
                + hlp_usd
                + free_cash
            )
            hlp_room_exit = max(0.0, cur_eq_exit * eff_max_hlp_share_exit - hlp_usd)
            for base in list(positions.keys()):
                pos = positions[base]
                opp = by_base.get(base)
                exit_reason = ""
                mmr_chk = _PerpMMR(pos.get("max_leverage", 10))
                if (
                    float(pos.get("perp_margin_usd", 0.0)) <= float(pos.get("perp_notional_usd", 0.0)) * mmr_chk
                    or float(pos.get("perp_liq_distance_pct", 100.0)) <= 0.0
                ):
                    exit_reason = "perp_margin_liquidation"
                elif opp is None:
                    if not market_online:
                        continue
                    pos["missing_streak"] = advance_streak(
                        pos.get("missing_streak", pos.get("missing_quote_ticks", 0)),
                        qualifies=True,
                        now_ms=ts_ms,
                        min_spacing_hours=cfg.min_streak_spacing_hours,
                    )
                    miss = streak_count(pos["missing_streak"])
                    pos["missing_quote_ticks"] = miss
                    if miss >= cfg.max_missing_ticks:
                        exit_reason = "missing_market"
                else:
                    pos["missing_quote_ticks"] = 0
                    pos.pop("missing_streak", None)
                    pos_boros_locked = (
                        cfg.enable_boros_fixed_lock
                        and pos.get("rate_mode") == "boros_fixed"
                        and ts_ms < int(pos.get("boros_maturity_ms") or 0)
                    )
                    held_h = float(pos.get("hours_held", 0.0))
                    is_rev_exit = pos.get("direction") == "reverse"
                    live_dir_apr = (
                        -opp.funding_apr_pct - float(pos.get("borrow_apr_pct", cfg.default_spot_borrow_apr_pct))
                        if is_rev_exit
                        else opp.funding_apr_pct
                    )
                    ntl_chk = float(pos.get("perp_notional_usd", 0.0))
                    est_exit_chk = ntl_chk * (cfg.one_way_fee_bps + float(pos.get("entry_l2_slip_bps", 3.0))) / 1e4
                    bleed_8h_usd = ntl_chk * (abs(min(0.0, live_dir_apr)) / 100.0) * (8.0 / HOURS_PER_YEAR)
                    bleed_allows_pre_payback_exit = (
                        cfg.payback_bleed_exit_cost_ratio <= 0.0
                        or bool(pos.get("payback_achieved"))
                        or held_h >= cfg.min_hold_hours_before_soft_exit
                        or bleed_8h_usd >= cfg.payback_bleed_exit_cost_ratio * max(est_exit_chk, 0.01)
                    )
                    hyst_dt_h = (
                        max(0.0, (ts_ms - int(pos["_last_hyst_ms"])) / 3_600_000.0)
                        if pos.get("_last_hyst_ms")
                        else 1.0
                    )
                    pos["_last_hyst_ms"] = ts_ms
                    alpha_12 = 1.0 - math.exp(-max(hyst_dt_h, 1.0) / max(cfg.exit_ewma_half_life_hours, 1.0))
                    prev_ewma_12 = float(pos.get("ewma_12h_apr_pct", live_dir_apr))
                    ewma_12h = alpha_12 * live_dir_apr + (1.0 - alpha_12) * prev_ewma_12
                    pos["ewma_12h_apr_pct"] = round(ewma_12h, 4)
                    if live_dir_apr < 0.0:
                        step_h = max(hyst_dt_h, 1.0)
                        pos["neg_carry_streak_hours"] = float(pos.get("neg_carry_streak_hours", 0.0)) + step_h
                        pos["neg_carry_cum_bleed_usd"] = (
                            float(pos.get("neg_carry_cum_bleed_usd", 0.0))
                            + ntl_chk * (abs(live_dir_apr) / 100.0) * (step_h / HOURS_PER_YEAR)
                        )
                    else:
                        pos["neg_carry_streak_hours"] = 0.0
                        pos["neg_carry_cum_bleed_usd"] = 0.0
                    if not pos_boros_locked and live_dir_apr <= cfg.emergency_flip_apr_pct:
                        exit_reason = f"hard_funding_flip({live_dir_apr:+.1f}%)"
                    elif not pos_boros_locked and cfg.enable_two_tier_exit_hysteresis and live_dir_apr <= 0.0:
                        hyst_bleed_hit = (
                            float(pos.get("neg_carry_streak_hours", 0.0)) >= float(cfg.hysteresis_min_neg_hours)
                            and float(pos.get("neg_carry_cum_bleed_usd", 0.0))
                            >= cfg.hysteresis_bleed_exit_cost_ratio * max(est_exit_chk, 0.01)
                        )
                        hyst_ewma_hit = (
                            ewma_12h < cfg.exit_ewma_apr_threshold
                            and held_h >= float(cfg.hysteresis_min_neg_hours)
                        )
                        if hyst_bleed_hit or hyst_ewma_hit:
                            exit_reason = f"hard_funding_flip({live_dir_apr:+.1f}%)"
                    elif not pos_boros_locked and live_dir_apr <= cfg.hard_flip_apr_pct:
                        pos["hard_flip_streak"] = advance_streak(
                            pos.get("hard_flip_streak"),
                            qualifies=True,
                            now_ms=ts_ms,
                            min_spacing_hours=cfg.min_streak_spacing_hours,
                        )
                        if (
                            streak_count(pos["hard_flip_streak"]) >= max(1, cfg.hard_flip_confirm_ticks)
                            and bleed_allows_pre_payback_exit
                        ):
                            exit_reason = f"hard_funding_flip({live_dir_apr:+.1f}%)"
                    elif opp.is_proxy_hedge and abs(opp.mark_basis_bps) > cfg.max_proxy_basis_bps * 1.5:
                        exit_reason = f"proxy_basis_break({opp.mark_basis_bps:+.1f}bps)"
                    elif not pos_boros_locked and live_dir_apr < cfg.exit_apr_pct:
                        pos.pop("hard_flip_streak", None)
                        low_apr_streaks[base] = advance_streak(
                            low_apr_streaks.get(base),
                            qualifies=True,
                            now_ms=ts_ms,
                            min_spacing_hours=cfg.min_streak_spacing_hours,
                        )
                        if (
                            streak_count(low_apr_streaks[base]) >= cfg.exit_confirm_ticks
                            and held_h >= cfg.min_hold_hours_before_soft_exit
                        ):
                            exit_reason = f"funding_decay({live_dir_apr:+.1f}%)"
                    elif (
                        not pos_boros_locked
                        and cfg.require_hlp_hurdle
                        and bool(pos.get("payback_achieved"))
                        and held_h >= max(24.0, cfg.min_hold_hours_before_soft_exit)
                        and hlp_room_exit >= float(pos.get("spot_notional_usd", 0.0)) * 0.5
                        and (
                            opp.net_deposit_apr_pct
                            + (
                                float(pos.get("collateral_apr_pct") or cfg.default_lst_collateral_apr_pct)
                                * (float(pos.get("spot_notional_usd", 0.0)) / max(float(pos.get("spot_notional_usd", 0.0)) + float(pos.get("perp_margin_usd", 0.0)), 1.0))
                                if (cfg.enable_yield_bearing_collateral and base in ("HYPE", "FEUSD"))
                                else 0.0
                            )
                        )
                        < hlp_apr * 0.65
                    ):
                        pos.pop("hard_flip_streak", None)
                        low_apr_streaks[base] = advance_streak(
                            low_apr_streaks.get(base),
                            qualifies=True,
                            now_ms=ts_ms,
                            min_spacing_hours=cfg.min_streak_spacing_hours,
                        )
                        if streak_count(low_apr_streaks[base]) >= cfg.exit_confirm_ticks:
                            exit_reason = f"hlp_opportunity_cost({opp.net_deposit_apr_pct:+.1f}%<HLP {hlp_apr:+.1f}%)"
                    else:
                        pos.pop("hard_flip_streak", None)
                        low_apr_streaks[base] = advance_streak(None, qualifies=False, now_ms=ts_ms)

                if exit_reason:
                    notional = float(pos["perp_notional_usd"])
                    exit_slip = 3.0
                    if opp is not None:
                        sb, sa = get_book(opp.spot_pair)
                        pb, pa = get_book(base)
                        # Closing forward: buy back perp + sell spot (short_hl=False); reverse: sell perp + buy spot (short_hl=True)
                        _, sl, full_ok = cds.compute_executable_cross_dex_entry_bps(
                            pb, pa, sb, sa, short_hl=(pos.get("direction") == "reverse"), clip_usd=notional
                        )
                        exit_slip = sl if (sl is not None and full_ok) else max(float(sl or 0.0), 3.0)
                    exit_cost = notional * (cfg.one_way_fee_bps + exit_slip) / 1e4
                    tick_costs_usd += exit_cost
                    # Release spot value + perp margin back to free cash (minus exit cost)
                    perp_rem = (
                        max(0.0, float(pos["perp_margin_usd"]))
                        if bool(pos.get("only_isolated", False))
                        else float(pos["perp_margin_usd"])
                    )
                    released_usd = (
                        float(pos["spot_notional_usd"])
                        + perp_rem
                        + float(pos.get("boros_margin_usd") or 0.0)
                        - exit_cost
                    )
                    free_cash = round(free_cash + released_usd, 4)
                    tot_rt_cost = float(pos.get("cum_cost_usd", 0.0)) + exit_cost
                    gross_cb = (
                        float(pos.get("cum_funding_usd", 0.0))
                        + float(pos.get("cum_basis_mtm_usd", 0.0))
                        + float(pos.get("cum_collateral_yield_usd", 0.0))
                    )
                    final_net_pnl = round(gross_cb - tot_rt_cost, 4)
                    paid_back_ok = gross_cb >= tot_rt_cost
                    state["closed_positions_count"] = int(state.get("closed_positions_count", 0)) + 1
                    if paid_back_ok:
                        state["payback_achieved_count"] = int(state.get("payback_achieved_count", 0)) + 1
                    trade_rows.append(
                        {
                            "tick_ms": ts_ms,
                            "observed_at_utc": obs_utc,
                            "action": "CLOSE",
                            "base_symbol": base,
                            "spot_pair": pos["spot_pair"],
                            "notional_usd": round(notional, 2),
                            "funding_apr_pct": opp.funding_apr_pct if opp else 0.0,
                            "cost_usd": round(exit_cost, 4),
                            "round_trip_cost_usd": round(tot_rt_cost, 4),
                            "hours_held": round(float(pos.get("hours_held", 0.0)), 2),
                            "final_net_pnl_usd": final_net_pnl,
                            "funding_pnl_usd": round(float(pos.get("cum_funding_usd", 0.0)), 4),
                            "basis_pnl_usd": round(float(pos.get("cum_basis_mtm_usd", 0.0)), 4),
                            "entry_spread_apr_pct": float(pos.get("entry_funding_apr_pct", 0.0)),
                            "mae_bps": pos.get("mae_bps"),
                            "mfe_bps": pos.get("mfe_bps"),
                            "paid_back": paid_back_ok,
                            "reason": exit_reason,
                        }
                    )
                    del positions[base]
                    low_apr_streaks.pop(base, None)
                    closed_this_tick.add(base)

        # 5. Update clean persistence streaks & evaluate new entries
        if nav_guard_triggered:
            clean_streaks = dict(state.get("clean_streaks") or {})
        else:
            eligible_bases = {o.base_symbol for o in scan.opportunities if o.eligible}
            clean_streaks = update_streak_map(
                state.get("clean_streaks") or {},
                eligible_bases,
                now_ms=ts_ms,
                min_spacing_hours=cfg.min_streak_spacing_hours,
                keep_non_qualifying=True,
            )
        hurdle_apr = hlp_apr * cfg.hlp_hurdle_mult if cfg.require_hlp_hurdle else float("-inf")

        # Recompute total equity before sizing new entries
        deployed_eq = sum(
            float(p["spot_notional_usd"]) + float(p["perp_margin_usd"]) + float(p.get("boros_margin_usd") or 0.0)
            for p in positions.values()
        )
        cur_equity = round(deployed_eq + hlp_usd + free_cash, 2)
        min_free_cash = cur_equity * cfg.min_cash_buffer_share

        if not nav_guard_triggered:
            base_target_hlp = cur_equity * min(cfg.hlp_reserve_share, cfg.max_hlp_reserve_share)
            if not cfg.enable_idle_hlp_sweep:
                # Standard fixed-share HLP reserve (10% target with 2% deadband)
                if abs(hlp_usd - base_target_hlp) / max(cur_equity, 1.0) > 0.02:
                    delta_hlp = base_target_hlp - hlp_usd
                    if delta_hlp > 0 and free_cash - delta_hlp >= min_free_cash:
                        hlp_usd = round(hlp_usd + delta_hlp, 4)
                        free_cash = round(free_cash - delta_hlp, 4)
                    elif delta_hlp < 0:
                        hlp_usd = round(hlp_usd + delta_hlp, 4)
                        free_cash = round(free_cash - delta_hlp, 4)
            else:
                # Release swept HLP cash down toward base_target_hlp if new qualifying entries or hot buffer need USDC
                std_roe_floor = (
                    max(hlp_apr, cfg.tier0_lending_apr_pct) + cfg.min_roe_excess_over_reserve_apr_pct
                    if cfg.min_roe_excess_over_reserve_apr_pct > 0.0
                    else float("-inf")
                )
                qual_cnt = sum(
                    1
                    for o in scan.opportunities
                    if o.eligible
                    and o.base_symbol not in positions
                    and o.base_symbol not in closed_this_tick
                    and streak_count(clean_streaks.get(o.base_symbol)) >= cfg.min_clean_streak
                    and o.net_deposit_apr_pct >= hurdle_apr
                    and (
                        cfg.min_roe_excess_over_reserve_apr_pct <= 0.0
                        or (
                            o.net_deposit_apr_pct
                            + (
                                cfg.default_lst_collateral_apr_pct * (o.capital_efficiency_pct / 100.0)
                                if (cfg.enable_yield_bearing_collateral and o.base_symbol in ("HYPE", "FEUSD"))
                                else 0.0
                            )
                        )
                        > std_roe_floor
                    )
                )
                hot_buf_pre = cur_equity * max(cfg.min_cash_buffer_share, cfg.idle_sweep_hot_cash_share)
                needed_cash = hot_buf_pre + min(max(0, cfg.max_slots - len(positions)), qual_cnt) * cfg.slot_equity_usd
                if free_cash < needed_cash and hlp_usd > base_target_hlp:
                    release = min(hlp_usd - base_target_hlp, needed_cash - free_cash)
                    if release > 0:
                        hlp_usd = round(hlp_usd - release, 4)
                        free_cash = round(free_cash + release, 4)

            stability_cache: dict[str, tuple[float, float] | None] = {}
            eff_boros_open = (
                boros_rates
                if boros_rates is not None
                else (
                    load_local_boros_fixed_rates(data_root or state_dir.parent, now_ms=ts_ms)
                    if cfg.enable_boros_fixed_lock
                    else {}
                )
            )

            settlement_window_ok = (not cfg.enforce_settlement_window) or is_good_settlement_entry_window(ts_ms)
            sp_blacklist = {str(c).strip().upper() for c in cfg.blacklisted_coins if str(c).strip()}
            for opp in ([] if (exit_only or not settlement_window_ok) else scan.opportunities):
                if len(positions) >= cfg.max_slots:
                    break
                if not opp.eligible or opp.base_symbol in positions or opp.base_symbol in closed_this_tick:
                    continue
                if opp.base_symbol.strip().upper() in sp_blacklist:
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hyperliquid", apr_pct=opp.net_deposit_apr_pct, reason="other", detail="blacklisted_coin")
                    continue
                if streak_count(clean_streaks.get(opp.base_symbol)) < cfg.min_clean_streak:
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hyperliquid", apr_pct=opp.net_deposit_apr_pct, reason="persistence", detail=f"streak={streak_count(clean_streaks.get(opp.base_symbol))}")
                    continue

                slot_eq = cfg.slot_equity_usd
                if opp.is_proxy_hedge:
                    slot_eq *= cfg.proxy_slot_scale
                if opp.only_isolated:
                    slot_eq *= cfg.isolated_slot_scale
                eff_lev_open = resolve_tier_perp_leverage(opp.asset_tier, cfg, max_leverage=opp.max_leverage)
                if opp.base_symbol.upper() in squeeze_coins:
                    eff_lev_open = min(eff_lev_open, 1.25)
                cap_eff = eff_lev_open / (eff_lev_open + 1.0)
                boosted_entry_slip: float | None = None
                if (
                    cfg.high_conviction_slot_scale > 1.0
                    and not opp.is_proxy_hedge
                    and not opp.only_isolated
                    and opp.funding_apr_pct >= 20.0
                    and opp.entry_l2_slip_bps is not None
                    and opp.entry_l2_slip_bps <= 2.0
                ):
                    candidate_slot_eq = min(cur_equity * 0.22, slot_eq * cfg.high_conviction_slot_scale)
                    boosted_clip_usd = candidate_slot_eq * cap_eff
                    if book_fetcher is not None or http_client is not None:
                        try:
                            pb, pa = get_book(opp.base_symbol)
                            sb, sa = get_book(opp.spot_pair)
                            _b_exec, b_entry, b_full_ok = cds.compute_executable_cross_dex_entry_bps(
                                pb, pa, sb, sa, short_hl=(opp.direction != "reverse"), clip_usd=boosted_clip_usd
                            )
                            if b_full_ok and b_entry is not None and b_entry <= cfg.max_l2_slip_bps:
                                slot_eq = candidate_slot_eq
                                boosted_entry_slip = b_entry
                        except Exception:
                            pass
                if (
                    cfg.slow_payback_slot_scale < 1.0
                    and opp.payback_hours is not None
                    and opp.payback_hours > cfg.fast_payback_hours
                ):
                    slot_eq *= max(0.25, cfg.slow_payback_slot_scale)
                col_bonus_apr = (
                    cfg.default_lst_collateral_apr_pct * cap_eff
                    if (cfg.enable_yield_bearing_collateral and opp.base_symbol in ("HYPE", "FEUSD"))
                    else 0.0
                )
                opp_total_net_apr = opp.net_deposit_apr_pct + col_bonus_apr
                opp_cap_eff = (opp.capital_efficiency_pct / 100.0) if opp.capital_efficiency_pct > 0 else cap_eff
                eff_opp_apr = (opp.net_deposit_apr_pct / opp_cap_eff) if opp_cap_eff > 0 else 0.0
                expected_roe = eff_opp_apr * cap_eff + col_bonus_apr
                needs_overflow_bypass = opp_total_net_apr < hurdle_apr
                if (
                    not needs_overflow_bypass
                    and cfg.min_roe_excess_over_reserve_apr_pct > 0.0
                    and expected_roe
                    <= max(hlp_apr, cfg.tier0_lending_apr_pct) + cfg.min_roe_excess_over_reserve_apr_pct
                ):
                    needs_overflow_bypass = True

                overflow_only_cap: float | None = None
                is_core_pair = opp.base_symbol.upper() in {"BTC", "ETH"} or opp.spot_token.upper() in {"UBTC", "UETH"}
                if needs_overflow_bypass:
                    if cfg.min_roe_excess_over_reserve_apr_pct > 0.0 and expected_roe <= cfg.tier0_lending_apr_pct + 1.0:
                        continue
                    # When idle HLP sweep is enabled and HLP reserve capacity is already saturated,
                    # excess cash above (hot_buffer + remaining_hlp_room) earns 0.0% — deploy that
                    # overflow into eligible positive-carry slots without pulling capital out of HLP.
                    # Core pairs (BTC, ETH, UBTC/BTC, UETH/ETH) may deploy excess free_cash above min_cash_buffer_share.
                    if cfg.enable_idle_hlp_sweep and cfg.require_hlp_hurdle:
                        buf_share = (
                            cfg.min_cash_buffer_share
                            if is_core_pair
                            else max(cfg.min_cash_buffer_share, cfg.idle_sweep_hot_cash_share)
                        )
                        hot_buf_cur = cur_equity * buf_share
                        max_hlp_cur = cur_equity * max(cfg.hlp_reserve_share, cfg.idle_sweep_max_hlp_share)
                        rem_hlp_room = max(0.0, max_hlp_cur - hlp_usd)
                        overflow_cash = max(0.0, (free_cash - hot_buf_cur) - rem_hlp_room)
                        if overflow_cash < slot_eq * 0.5:
                            continue
                        overflow_only_cap = overflow_cash
                    elif is_core_pair and cfg.require_hlp_hurdle:
                        overflow_cash = max(0.0, free_cash - min_free_cash)
                        if overflow_cash < slot_eq * 0.5:
                            continue
                        overflow_only_cap = overflow_cash
                    else:
                        record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hyperliquid", apr_pct=opp_total_net_apr, reason="roe_hurdle", detail=f"net={opp_total_net_apr:.1f}%<hurdle={hurdle_apr:.1f}%")
                        continue

                if cfg.require_7d_funding_stability and http_client is not None:
                    if opp.base_symbol not in stability_cache:
                        stability_cache[opp.base_symbol] = fetch_7d_funding_stability(
                            http_client, opp.base_symbol, ts_ms, info_url=info_url
                        )
                    stab = stability_cache[opp.base_symbol]
                    if stab is not None:
                        med_7d, pos_7d = stab
                        if opp.direction == "reverse":
                            if (-med_7d) < cfg.min_7d_median_apr_pct or (100.0 - pos_7d) < cfg.min_7d_positive_share_pct:
                                record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hyperliquid", apr_pct=opp_total_net_apr, reason="persistence", detail="7d_stability_rev")
                                continue
                        elif med_7d < cfg.min_7d_median_apr_pct or pos_7d < cfg.min_7d_positive_share_pct:
                            record_gate_rejection(state, ts_ms=ts_ms, symbol=opp.base_symbol, venue="hyperliquid", apr_pct=opp_total_net_apr, reason="persistence", detail="7d_stability")
                            continue

                available_to_deploy = max(0.0, free_cash - min_free_cash)
                if overflow_only_cap is not None:
                    available_to_deploy = min(available_to_deploy, overflow_only_cap)
                if available_to_deploy < slot_eq * 0.5:
                    if overflow_only_cap is not None:
                        continue
                    break
                alloc_eq = min(slot_eq, available_to_deploy)
                notional = alloc_eq * cap_eff
                perp_margin = alloc_eq - notional
                entry_slip = (
                    float(boosted_entry_slip)
                    if boosted_entry_slip is not None
                    else (float(opp.entry_l2_slip_bps) if opp.entry_l2_slip_bps is not None else 3.0)
                )
                entry_cost = notional * (cfg.one_way_fee_bps + entry_slip) / 1e4
                if perp_margin <= entry_cost:
                    continue
                perp_margin_after_fee = perp_margin - entry_cost
                qty = notional / opp.spot_mid_px

                tick_costs_usd += entry_cost
                free_cash = round(free_cash - alloc_eq, 4)
                mmr_open = _PerpMMR(opp.max_leverage)
                open_rate_mode = "floating"
                open_boros_apr = None
                open_boros_mat_ms = None
                open_boros_margin = 0.0
                if cfg.enable_boros_fixed_lock and opp.base_symbol.upper() in eff_boros_open:
                    b_info = eff_boros_open[opp.base_symbol.upper()]
                    b_bid = _f(b_info.get("fixed_bid_apr_pct"))
                    b_mat_ms = int(b_info.get("maturity_ms") or 0)
                    b_days = (
                        (b_mat_ms - ts_ms) / 86_400_000.0
                        if b_mat_ms > ts_ms
                        else max(7.0, _f(b_info.get("days_to_maturity"), 28.0))
                    )
                    fee_drag_open = (cfg.boros_fee_drag_bps / 100.0) * (365.0 / max(b_days, 7.0))
                    net_coupon_open = b_bid - fee_drag_open
                    eff_fixed = net_coupon_open / (1.0 + max(0.0, cfg.boros_margin_share))
                    req_bm = round((qty * opp.perp_mark_px) * cfg.boros_margin_share, 2)
                    eff_boros_hurdle = (
                        boros.compute_boros_ttm_lock_hurdle_apr(
                            b_days,
                            base_edge_apr_pct=cfg.boros_lock_min_edge_apr_pct,
                            boros_fee_bps=cfg.boros_fee_drag_bps,
                        )
                        if cfg.use_dynamic_boros_ttm_hurdle
                        else cfg.boros_lock_min_edge_apr_pct
                    )
                    if (
                        b_days >= 7.0
                        and eff_fixed - opp.funding_apr_pct >= eff_boros_hurdle
                        and (available_to_deploy - alloc_eq) >= req_bm
                    ):
                        open_rate_mode = "boros_fixed"
                        open_boros_apr = round(net_coupon_open, 2)
                        open_boros_mat_ms = b_mat_ms if b_mat_ms > ts_ms else ts_ms + int(b_days * 86_400_000)
                        open_boros_margin = req_bm
                        free_cash = round(free_cash - open_boros_margin, 4)
                positions[opp.base_symbol] = {
                    "base_symbol": opp.base_symbol,
                    "spot_pair": opp.spot_pair,
                    "spot_token": opp.spot_token,
                    "asset_tier": opp.asset_tier,
                    "rate_mode": open_rate_mode,
                    "boros_locked_apr_pct": open_boros_apr,
                    "boros_maturity_ms": open_boros_mat_ms,
                    "boros_margin_usd": open_boros_margin,
                    "is_proxy_hedge": opp.is_proxy_hedge,
                    "only_isolated": opp.only_isolated,
                    "max_leverage": opp.max_leverage,
                    "qty": qty,
                    "entry_spot_px": opp.spot_mid_px,
                    "entry_perp_px": opp.perp_mark_px,
                    "last_spot_px": opp.spot_mid_px,
                    "last_perp_px": opp.perp_mark_px,
                    "spot_notional_usd": round(notional, 4),
                    "perp_notional_usd": round(qty * opp.perp_mark_px, 4),
                    "perp_margin_usd": round(perp_margin_after_fee, 4),
                    "effective_perp_leverage": round((qty * opp.perp_mark_px) / perp_margin_after_fee, 3),
                    "perp_liq_distance_pct": round(
                        max(0.0, (perp_margin_after_fee / max(qty * opp.perp_mark_px, 1.0) - mmr_open) / (1.0 + mmr_open) * 100.0),
                        2,
                    ),
                    "entry_funding_apr_pct": opp.funding_apr_pct,
                    "live_funding_apr_pct": opp.funding_apr_pct,
                    "entry_exec_basis_bps": opp.exec_basis_bps,
                    "live_mark_basis_bps": opp.mark_basis_bps,
                    "entry_l2_slip_bps": entry_slip,
                    "entry_cost_usd": round(entry_cost, 4),
                    "cum_cost_usd": round(entry_cost, 4),
                    "cum_funding_usd": 0.0,
                    "cum_basis_mtm_usd": 0.0,
                    "cum_collateral_yield_usd": 0.0,
                    "collateral_apr_pct": (
                        round(cfg.default_lst_collateral_apr_pct, 2)
                        if (cfg.enable_yield_bearing_collateral and opp.base_symbol in ("HYPE", "FEUSD"))
                        else 0.0
                    ),
                    "net_pnl_usd": round(-entry_cost, 4),
                    "hours_held": 0.0,
                    "opened_ms": ts_ms,
                    "last_accrual_ms": ts_ms,
                    "payback_achieved": False,
                    "direction": opp.direction,
                    "borrow_apr_pct": opp.borrow_apr_pct,
                    "cum_borrow_usd": 0.0,
                    "opened_at_utc": obs_utc,
                }
                trade_rows.append(
                    {
                        "tick_ms": ts_ms,
                        "observed_at_utc": obs_utc,
                        "action": "OPEN",
                        "base_symbol": opp.base_symbol,
                        "spot_pair": opp.spot_pair,
                        "notional_usd": round(notional, 2),
                        "funding_apr_pct": opp.funding_apr_pct,
                        "cost_usd": round(entry_cost, 4),
                        "reason": f"streak={streak_count(clean_streaks[opp.base_symbol])},basis={opp.exec_basis_bps}bps",
                    }
                )

        # 5b. Smart Idle-Cash HLP Auto-Sweep (zero entry fee; respects hot margin buffer & 4-day lockup cap)
        if cfg.enable_idle_hlp_sweep and not nav_guard_triggered:
            post_deployed_eq = sum(
                float(p["spot_notional_usd"])
                + float(p["perp_margin_usd"])
                + (float(p.get("boros_margin_usd") or 0.0) if p.get("rate_mode") == "boros_fixed" else 0.0)
                for p in positions.values()
            )
            post_eq = round(post_deployed_eq + hlp_usd + free_cash, 2)
            hot_buf = post_eq * max(cfg.min_cash_buffer_share, cfg.idle_sweep_hot_cash_share)
            min_hlp = post_eq * min(cfg.hlp_reserve_share, cfg.idle_sweep_max_hlp_share)
            max_hlp = post_eq * max(cfg.hlp_reserve_share, cfg.idle_sweep_max_hlp_share)
            desired_hlp = min(max_hlp, max(min_hlp, post_eq - post_deployed_eq - hot_buf))
            if abs(desired_hlp - hlp_usd) / max(post_eq, 1.0) > 0.02:
                delta_sweep = desired_hlp - hlp_usd
                if delta_sweep > 0 and free_cash - delta_sweep >= post_eq * cfg.min_cash_buffer_share:
                    hlp_usd = round(hlp_usd + delta_sweep, 4)
                    free_cash = round(free_cash - delta_sweep, 4)
                elif delta_sweep < 0:
                    hlp_usd = round(hlp_usd + delta_sweep, 4)
                    free_cash = round(free_cash - delta_sweep, 4)

        # 6. Compute final equity, exit-cost liquidation NAV & Neutral-style Live Risk & Exposure telemetry
        for p in positions.values():
            est_slip = float(p.get("entry_l2_slip_bps", 3.0))
            est_exit_usd = round(float(p["spot_notional_usd"]) * (cfg.one_way_fee_bps + est_slip) / 1e4, 4)
            p["est_exit_cost_usd"] = est_exit_usd
            p["liquidation_net_pnl_usd"] = round(float(p.get("net_pnl_usd", 0.0)) - est_exit_usd, 4)

        spot_total_usd = sum(float(p["spot_notional_usd"]) for p in positions.values())
        perp_total_usd = sum(float(p["perp_notional_usd"]) for p in positions.values())
        perp_margin_total_usd = sum(float(p["perp_margin_usd"]) for p in positions.values())
        boros_margin_total = sum(
            float(p.get("boros_margin_usd") or 0.0)
            for p in positions.values()
            if p.get("rate_mode") == "boros_fixed"
        )
        final_equity = round(spot_total_usd + perp_margin_total_usd + boros_margin_total + hlp_usd + free_cash, 2)
        est_exit_costs_usd = round(sum(float(p.get("est_exit_cost_usd", 0.0)) for p in positions.values()), 2)
        liquidation_equity_usd = round(final_equity - est_exit_costs_usd, 2)
        start_cap = float(state.get("starting_capital_usd", cfg.starting_capital_usd))
        ret_pct = round((final_equity / start_cap - 1.0) * 100.0, 4) if start_cap > 0 else 0.0
        share_price = round(final_equity / start_cap, 6) if start_cap > 0 else 1.0

        gross_notional_usd = spot_total_usd + perp_total_usd + hlp_usd
        gross_leverage = round(gross_notional_usd / max(final_equity, 1.0), 3)
        lev_30d_avg, lev_30d_max = _compute_30d_leverage_stats(ticks_path, gross_leverage, ts_ms)
        net_delta_usd = round(spot_total_usd - perp_total_usd, 2)
        net_delta_pct = round(net_delta_usd / max(final_equity, 1.0) * 100.0, 4)
        min_liq_dist = (
            min(float(p.get("perp_liq_distance_pct", 100.0)) for p in positions.values()) if positions else 100.0
        )

        # Weighted live expected APR across deployed portfolio (spot+perp funding/Boros lock + HLP reserve)
        def _pos_expected_apr(p_row: dict[str, Any]) -> float:
            if (
                p_row.get("rate_mode") == "boros_fixed"
                and ts_ms < int(p_row.get("boros_maturity_ms") or 0)
                and _f(p_row.get("boros_locked_apr_pct")) > 0.0
            ):
                return _f(p_row.get("boros_locked_apr_pct"))
            return float(p_row.get("live_funding_apr_pct", 0.0))

        blended_apr_num = (
            sum(float(p["perp_notional_usd"]) * _pos_expected_apr(p) for p in positions.values())
            + hlp_usd * hlp_apr
        )
        blended_portfolio_apr_pct = round(blended_apr_num / max(final_equity, 1.0), 2)

        tier_breakdown: dict[str, float] = {}
        for p in positions.values():
            tier = str(p.get("asset_tier") or "Crypto - Small/Meme")
            tier_breakdown[tier] = round(
                tier_breakdown.get(tier, 0.0) + float(p["spot_notional_usd"]) + float(p["perp_margin_usd"]), 2
            )
        if hlp_usd > 0:
            tier_breakdown["HLP Vault Reserve"] = round(hlp_usd, 2)
        if free_cash > 0:
            tier_breakdown["Free USDC Buffer"] = round(free_cash, 2)

        venue_breakdown = {
            "HyperCore Spot": round(spot_total_usd, 2),
            "HyperCore Perp Margin": round(perp_margin_total_usd, 2),
            "HyperCore HLP Vault": round(hlp_usd, 2),
            "Free USDC Reserve": round(free_cash, 2),
        }
        if boros_margin_total > 0:
            venue_breakdown["Pendle Boros Margin"] = round(boros_margin_total, 2)

        state.update(
            {
                "equity_usd": final_equity,
                "est_exit_costs_usd": est_exit_costs_usd,
                "liquidation_equity_usd": liquidation_equity_usd,
                "share_price": share_price,
                "return_pct": ret_pct,
                "hlp_reserve_usd": round(hlp_usd, 4),
                "hlp_reserve_share_pct": round(hlp_usd / max(final_equity, 1.0) * 100.0, 2),
                "hlp_apr_pct": hlp_apr,
                "hlp_tvl_usd": scan.hlp_tvl_usd,
                "free_cash_usd": round(free_cash, 4),
                "blended_portfolio_apr_pct": blended_portfolio_apr_pct,
                "cum_funding_usd": round(float(state.get("cum_funding_usd", 0.0)) + tick_funding_usd, 4),
                "cum_hlp_yield_usd": round(float(state.get("cum_hlp_yield_usd", 0.0)) + tick_hlp_usd, 4),
                "cum_collateral_yield_usd": round(float(state.get("cum_collateral_yield_usd", 0.0)) + tick_collateral_yield_usd, 4),
                "cum_basis_mtm_usd": round(float(state.get("cum_basis_mtm_usd", 0.0)) + tick_basis_mtm_usd, 4),
                "cum_costs_usd": round(float(state.get("cum_costs_usd", 0.0)) + tick_costs_usd, 4),
                "last_tick_ms": prev_ms if (nav_guard_triggered or exit_only) else ts_ms,
                "last_risk_check_ms": (prev_risk_ms if nav_guard_triggered else ts_ms) if exit_only else prev_risk_ms,
                "last_hlp_accrual_ms": prev_hlp_ms if nav_guard_triggered else ts_ms,
                "last_clamped_ms": ts_ms if nav_guard_triggered else 0,
                "nav_guard_pending_ms": nav_guard_pending,
                "nav_guard_pending_ret_pct": nav_guard_pending_ret,
                "observed_at_utc": obs_utc,
                "positions": positions,
                "clean_streaks": clean_streaks,
                "low_apr_streaks": low_apr_streaks,
                "risk_telemetry": {
                    "gross_leverage": gross_leverage,
                    "leverage_30d_avg": lev_30d_avg,
                    "leverage_30d_max": lev_30d_max,
                    "active_assets": len(positions),
                    "venues_count": 1,
                    "net_delta_usd": net_delta_usd,
                    "net_delta_pct": net_delta_pct,
                    "min_perp_liq_distance_pct": round(min_liq_dist, 2),
                    "venue_breakdown_usd": venue_breakdown,
                    "asset_tier_breakdown_usd": tier_breakdown,
                    "nav_guard_triggered": nav_guard_triggered,
                    "nav_guard_reason": nav_guard_reason,
                },
            }
        )

        # Append Parquet ledgers BEFORE committing state.json so a mid-write SIGTERM/error retries cleanly.
        _append_parquet(
            ticks_path,
            [
                {
                    "tick_ms": ts_ms,
                    "observed_at_utc": obs_utc,
                    "equity_usd": final_equity,
                    "share_price": share_price,
                    "return_pct": ret_pct,
                    "gross_leverage": gross_leverage,
                    "net_delta_pct": net_delta_pct,
                    "active_assets": len(positions),
                    "hlp_reserve_usd": round(hlp_usd, 2),
                    "blended_portfolio_apr_pct": blended_portfolio_apr_pct,
                    "tick_funding_usd": round(tick_funding_usd, 4),
                    "tick_hlp_usd": round(tick_hlp_usd, 4),
                    "tick_basis_mtm_usd": round(tick_basis_mtm_usd, 4),
                    "tick_costs_usd": round(tick_costs_usd, 4),
                    "nav_guard_triggered": nav_guard_triggered,
                }
            ],
        )
        _append_parquet(trades_path, trade_rows)
        _write_json_atomic(state_path, state)

        return {
            "status": "ok",
            "state": state,
            "scan": scan.to_dict(),
            "trades_this_tick": trade_rows,
        }
    finally:
        if own_client and http_client is not None:
            http_client.close()


# --------------------------------------------------------------------------- Formatting


def format_spot_perp_scan_markdown(snap: SpotPerpScanSnapshot) -> str:
    elig = [o for o in snap.opportunities if o.eligible]
    lines = [
        f"# HyperCore Native Spot + Perp Funding Arb Scan ({snap.observed_at_utc})",
        "",
        f"- **Matched Pairs:** `{len(snap.opportunities)}` (`{len(elig)}` eligible) · "
        f"**Target Clip:** `${snap.clip_usd:,.0f}` · **Perp Lev:** `{snap.target_perp_leverage:.1f}x` · "
        f"**Fee Mode:** `{'Maker ALO' if snap.use_maker_fees else 'Taker'}`",
        f"- **HLP Reserve Benchmark (10% sleeve):** **`{snap.hlp_apr_pct:+.2f}%` APR** (TVL `${snap.hlp_tvl_usd/1e6:,.2f}M`)",
        "",
        "| Pair (Spot -> Perp) | Tier | Spot Vol | Perp APR | Net Dep APR | Exec Basis | L2 Slip | Payback | Boros Fix | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for o in snap.opportunities[:20]:
        proxy_tag = " [proxy]" if o.is_proxy_hedge else ""
        basis_s = f"{o.exec_basis_bps:+.1f} bps" if o.exec_basis_bps is not None else f"{o.mark_basis_bps:+.1f} (m)"
        slip_s = f"{o.entry_l2_slip_bps:.1f} bps" if o.entry_l2_slip_bps is not None else "—"
        pb_s = f"{o.payback_hours:.0f}h" if o.payback_hours is not None else "—"
        bor_s = f"{o.boros_fixed_apr_pct:+.2f}%" if o.boros_fixed_apr_pct is not None else "—"
        st_s = "✅ ELIGIBLE" if o.eligible else f"⏸ {o.reject_reason}"
        lines.append(
            f"| **{o.spot_token} -> {o.base_symbol}** (`{o.spot_pair}`){proxy_tag} | {o.asset_tier} | "
            f"${o.spot_day_vol_usd/1e6:.2f}M | {o.funding_apr_pct:+.2f}% | **{o.net_deposit_apr_pct:+.2f}%** | "
            f"{basis_s} | {slip_s} | {pb_s} | {bor_s} | {st_s} |"
        )
    return "\n".join(lines) + "\n"


def format_spot_perp_paper_markdown(result: dict[str, Any]) -> str:
    st = result["state"]
    rt = st.get("risk_telemetry") or {}
    positions = list((st.get("positions") or {}).values())
    lines = [
        f"# HyperCore Spot + Perp + 10% HLP Paper Ledger ({st.get('observed_at_utc', '')})",
        "",
        f"- **Equity:** `${st['equity_usd']:,.2f}` (`{st['return_pct']:+.4f}%` · Share `${st['share_price']:.4f}`)",
        f"- **Blended Portfolio APR:** **`{st.get('blended_portfolio_apr_pct', 0.0):+.2f}%`** · "
        f"**HLP Reserve:** `${st['hlp_reserve_usd']:,.2f}` (`{st.get('hlp_reserve_share_pct', 0.0):.1f}%` @ `{st['hlp_apr_pct']:+.2f}%`) · "
        f"**Free Cash:** `${st['free_cash_usd']:,.2f}`",
        f"- **PnL Attribution:** Funding `${st['cum_funding_usd']:+.2f}` · HLP `${st['cum_hlp_yield_usd']:+.2f}` · "
        f"Basis MTM `${st['cum_basis_mtm_usd']:+.2f}` · Costs `-${st['cum_costs_usd']:.2f}`",
        f"- **Risk Telemetry:** Leverage `{rt.get('gross_leverage', 0):.2f}x` "
        f"(30D avg `{rt.get('leverage_30d_avg', 0):.2f}x` / max `{rt.get('leverage_30d_max', 0):.2f}x`) · "
        f"Net Delta `{rt.get('net_delta_pct', 0):+.3f}%` · Min Perp Liq Dist `{rt.get('min_perp_liq_distance_pct', 100):.1f}%`",
        "",
    ]
    if positions:
        lines += [
            "| Asset | Spot Pair | Tier | Notional | Perp Lev | Live APR | Funding PnL | Net PnL | Hours |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for p in sorted(positions, key=lambda x: -float(x.get("perp_notional_usd", 0.0))):
            lines.append(
                f"| **{p['base_symbol']}** ({p['spot_token']}) | `{p['spot_pair']}` | {p['asset_tier']} | "
                f"${p['perp_notional_usd']:,.0f} | {p['effective_perp_leverage']:.2f}x | "
                f"{p['live_funding_apr_pct']:+.2f}% | ${p['cum_funding_usd']:+.2f} | "
                f"${p['net_pnl_usd']:+.2f} | {p['hours_held']:.1f}h |"
            )
    else:
        lines.append("_No open Spot+Perp slots yet (waiting for clean persistence streak or eligible funding)._")
    return "\n".join(lines) + "\n"


def format_spot_perp_paper_telegram_rich_html(result: dict[str, Any]) -> str:
    st = result["state"]
    rt = st.get("risk_telemetry") or {}
    pos_cnt = len(st.get("positions") or {})
    return (
        f"<h1>⚡ HyperCore Spot+Perp + 10% HLP · {html.escape(str(st.get('observed_at_utc', '')))}</h1>"
        f"<p>Equity: <b>${st['equity_usd']:,.2f}</b> ({st['return_pct']:+.3f}%) · "
        f"Blended APR: <b>{st.get('blended_portfolio_apr_pct', 0.0):+.2f}%</b> · "
        f"Slots: <b>{pos_cnt}</b> · HLP: <b>${st['hlp_reserve_usd']:,.0f}</b> ({st['hlp_apr_pct']:+.1f}%)</p>"
        f"<p>Leverage: <b>{rt.get('gross_leverage', 0):.2f}x</b> (30D max {rt.get('leverage_30d_max', 0):.2f}x) · "
        f"Delta: {rt.get('net_delta_pct', 0):+.3f}% · Funding ${st['cum_funding_usd']:+.2f} · HLP ${st['cum_hlp_yield_usd']:+.2f}</p>"
    )
