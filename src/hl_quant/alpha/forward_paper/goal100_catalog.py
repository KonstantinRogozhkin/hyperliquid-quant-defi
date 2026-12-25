"""Loader and typed specs for the 100 orthogonal Goal-100 forward-paper strategies."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from typing import Any

GOAL100_SPECS_PATH = Path(__file__).with_name("goal100_specs.json")
VALID_KERNELS: frozenset[str] = frozenset(
    {
        "vol_hedged_pair",
        "basket_trend_carry",
        "cs_equity_factor",
        "cs_crypto_1d_factor",
        "cs_crypto_4h_factor",
        "uw_hip3_factor",
    }
)


@dataclass(frozen=True, slots=True)
class Goal100Spec:
    """Declarative specification for one isolated 0%-capital Goal-100 OOS candidate."""

    candidate_id: str
    rank: int
    tier: str
    division: str
    pipeline_route: str
    target_phase: str
    family: str
    label_en: str
    label_ru: str
    venues: tuple[str, ...]
    rebalance_hours: int
    target_cycles: int
    research_sharpe: float
    research_apr_pct: float
    research_max_dd_pct: float
    taker_fee_bps: float
    maker_fee_bps: float
    initial_capital_usd: float
    kernel: str
    params: dict[str, Any]
    group: str = "goal_100"
    signal_version: int = 1  # raise it when the signal or the weights change: the track then starts from zero


@lru_cache(maxsize=1)
def load_goal100_catalog() -> tuple[dict[str, tuple[str, ...]], tuple[Goal100Spec, ...]]:
    """Load reusable universes and the 100 Goal-100 strategy specs from JSON."""
    raw = json.loads(GOAL100_SPECS_PATH.read_text(encoding="utf-8"))
    universes: dict[str, tuple[str, ...]] = {
        str(k): tuple(str(sym) for sym in v)
        for k, v in (raw.get("universes") or {}).items()
        if isinstance(v, list)
    }
    specs: list[Goal100Spec] = []
    for item in raw.get("strategies") or []:
        specs.append(
            Goal100Spec(
                candidate_id=str(item["candidate_id"]),
                rank=int(item["rank"]),
                tier=str(item["tier"]),
                division=str(item["division"]),
                pipeline_route=str(item["pipeline_route"]),
                target_phase=str(item["target_phase"]),
                family=str(item["family"]),
                label_en=str(item["label_en"]),
                label_ru=str(item["label_ru"]),
                venues=tuple(str(v) for v in (item.get("venues") or ())),
                rebalance_hours=int(item.get("rebalance_hours", 72)),
                target_cycles=int(item.get("target_cycles", 15)),
                research_sharpe=float(item.get("research_sharpe", 0.0)),
                research_apr_pct=float(item.get("research_apr_pct", 0.0)),
                research_max_dd_pct=float(item.get("research_max_dd_pct", 0.0)),
                taker_fee_bps=float(item.get("taker_fee_bps", 5.0)),
                maker_fee_bps=float(item.get("maker_fee_bps", 1.5)),
                initial_capital_usd=float(item.get("initial_capital_usd", 25_000.0)),
                kernel=str(item["kernel"]),
                params=dict(item.get("params") or {}),
                signal_version=int(item.get("signal_version", 1)),
            )
        )
    return universes, tuple(specs)


def resolve_universe(universes: dict[str, tuple[str, ...]], key: str | None) -> tuple[str, ...]:
    if not key:
        return ()
    return universes.get(key, ())


def all_required_yf_tickers() -> tuple[str, ...]:
    """Return deduplicated sorted Yahoo Finance tickers required by Goal-100 + regime engine."""
    universes, specs = load_goal100_catalog()
    tickers: set[str] = set(universes.get("regime_core_yf", ("^VIX", "^VIX3M", "^VIX9D", "SPY", "QQQ")))
    for s in specs:
        p = s.params
        if "yahoo" not in s.venues and s.kernel not in ("cs_equity_factor", "uw_hip3_factor"):
            continue
        uk = p.get("universe")
        if isinstance(uk, str) and uk in universes:
            tickers.update(universes[uk])
        for key in ("tickers", "long_leg", "short_leg", "long_yf", "pair"):
            val = p.get(key)
            if isinstance(val, list):
                tickers.update(str(t) for t in val)
        for key in ("bench", "short_fx"):
            val = p.get(key)
            if isinstance(val, str) and val:
                tickers.add(val)
        if not bool(p.get("is_crypto", False)):
            for pair in p.get("pairs") or []:
                if isinstance(pair, list):
                    tickers.update(str(t) for t in pair)
    from hl_quant.alpha.forward_paper.alpha_hunt_catalog import alpha_hunt_required_yf_tickers
    from hl_quant.alpha.forward_paper.super_alpha_catalog import super_alpha_required_yf_tickers

    tickers.update(super_alpha_required_yf_tickers())
    tickers.update(alpha_hunt_required_yf_tickers())
    tickers.discard("CL=F")
    tickers.discard("CL")
    tickers.discard("GOLD")
    tickers.discard("SNDK")
    return tuple(sorted(tickers))


def all_required_hl_coins() -> tuple[str, ...]:
    """Return deduplicated sorted Hyperliquid perp coins required by Goal-100."""
    universes, specs = load_goal100_catalog()
    coins: set[str] = {"BTC", "ETH", "SOL"}
    for s in specs:
        p = s.params
        if s.kernel in ("cs_crypto_1d_factor", "cs_crypto_4h_factor"):
            uk = p.get("universe")
            if isinstance(uk, str) and uk in universes:
                coins.update(universes[uk])
        if bool(p.get("is_crypto", False)):
            for pair in p.get("pairs") or []:
                if isinstance(pair, list):
                    coins.update(str(c) for c in pair)
        for key in ("coins", "short_hl"):
            val = p.get(key)
            if isinstance(val, list):
                coins.update(str(c) for c in val)
    from hl_quant.alpha.forward_paper.super_alpha_catalog import super_alpha_required_hl_coins

    coins.update(super_alpha_required_hl_coins())
    coins.discard("PAXG")
    return tuple(sorted(coins))
