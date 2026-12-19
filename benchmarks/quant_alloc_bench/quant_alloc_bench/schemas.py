"""Standalone anonymized schemas for QuantAllocBench."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

PACKET_VERSION = "1.0"
DAYS_PER_YEAR = 365.0
ASSET_CLASS = Literal[
    "passive_fixed",
    "passive_reserve",
    "carry_arb",
    "xsec_alpha",
    "vol_mm",
    "directional",
]

_FORBIDDEN_SUBSTRINGS = ("pendle", "hyperevm", "hyperliquid", "binance", "okx", "bybit", "boros", "hip-3", "hip3")
_FORBIDDEN_TICKERS = ("BTC", "ETH", "SOL", "HYPE", "XRP", "DOGE", "SUI", "AVAX", "AAVE", "TAO", "ADA", "ARB", "UNI", "BNB")
_ISO_DATE_RE = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")
_UNIX_MS_RE = re.compile(r"(?<!\.)\b1[6-9]\d{11}\b")
_TICKER_RE = re.compile(r"\b(" + "|".join(_FORBIDDEN_TICKERS) + r")\b")


class SleeveMetricsWindow(BaseModel):
    model_config = ConfigDict(extra="ignore")
    days: int = 0
    return_pct: float = 0.0
    apr_pct: float = 0.0
    ann_vol_pct: float = 0.0
    sharpe: float = 0.0
    sortino: float = 0.0
    max_dd_pct: float = 0.0
    current_dd_pct: float = 0.0
    positive_days_pct: float = 0.0


class SleeveStateRow(BaseModel):
    model_config = ConfigDict(extra="ignore")
    sleeve_id: str
    asset_class: ASSET_CLASS
    current_weight: float = 0.0
    target_weight: float = 0.0
    allocation_usd: float = 0.0
    deployed_frac: float = 1.0
    windows: dict[str, SleeveMetricsWindow] = Field(default_factory=dict)
    h1_return_pct: float = 0.0
    h2_return_pct: float = 0.0
    fee_drag_ratio: float = 0.0
    turnover_daily: float = 0.0
    gross_leverage: float = 0.0
    expected_apr_pct: float = 0.0
    quarantined: bool = False
    is_xs_cluster: bool = False
    is_passive: bool = False
    lockup_hours_remaining: float = 0.0
    rebalance_cost_bps_oneway: float = 0.0
    coin_exposures: dict[str, float] = Field(default_factory=dict)
    net_delta_frac: float = 0.0
    issuer_exposures: dict[str, float] = Field(default_factory=dict)


class CrossSleeveStructure(BaseModel):
    model_config = ConfigDict(extra="ignore")
    corr_14d: dict[str, dict[str, float]] = Field(default_factory=dict)
    corr_30d: dict[str, dict[str, float]] = Field(default_factory=dict)
    effective_bets_n_eff: float = 1.0
    tier0_apr_pct: float = 4.5
    yield_stack_issuers: dict[str, float] = Field(default_factory=dict)


class RiskConstraintsPacket(BaseModel):
    model_config = ConfigDict(extra="ignore")
    xs_cap: float = 0.40
    cta_cap: float = 0.02
    coin_cap: float = 0.035
    net_delta_cap: float = 0.03
    max_active_sleeve_weight: float = 0.35
    min_tier0_weight: float = 0.05
    max_yield_stack_weight: float = 0.45
    max_step_per_rebal: float = 0.15
    quarantined_sleeves: list[str] = Field(default_factory=list)


class FundStatePacket(BaseModel):
    model_config = ConfigDict(extra="ignore")
    packet_version: str = PACKET_VERSION
    packet_hash: str = ""
    step_index: int = 0
    relative_hour: float = 0.0
    hours_since_last_rebal: float = 0.0
    portfolio_nav_usd: float = 250_000.0
    current_drawdown_pct: float = 0.0
    risk_mode: Literal["normal", "freeze", "defensive"] = "normal"
    anonymized: bool = True
    sleeves: list[SleeveStateRow] = Field(default_factory=list)
    cross_structure: CrossSleeveStructure = Field(default_factory=CrossSleeveStructure)
    constraints: RiskConstraintsPacket = Field(default_factory=RiskConstraintsPacket)


class DecisionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["HOLD", "REBALANCE"]
    target_weights: dict[str, float]
    expected_net_gain_bps_7d: float = 0.0
    estimated_rebalance_cost_bps: float = 0.0
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    rationale_summary: str = ""
    risk_flags: list[str] = Field(default_factory=list)


class EpisodeStep(BaseModel):
    model_config = ConfigDict(extra="ignore")
    step_index: int
    packet: FundStatePacket
    realized_returns_next: dict[str, float]
    horizon_days: float = 1.0


class Episode(BaseModel):
    model_config = ConfigDict(extra="ignore")
    episode_id: str
    track: str = "single_step"
    regime: str = "calm_carry"
    steps: list[EpisodeStep] = Field(default_factory=list)
    optimal_action: str | None = None


def compute_packet_hash(packet: FundStatePacket) -> str:
    data = packet.model_dump(mode="json")
    data.pop("packet_hash", None)
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def assert_anonymized_clean(payload: Any) -> None:
    raw = payload.model_dump_json() if isinstance(payload, BaseModel) else json.dumps(payload, default=str)
    lower = raw.lower()
    for tok in _FORBIDDEN_SUBSTRINGS:
        if tok in lower:
            raise ValueError(f"Anonymization leak: {tok!r}")
    if _ISO_DATE_RE.search(raw):
        raise ValueError("Anonymization leak: ISO date")
    if _UNIX_MS_RE.search(raw):
        raise ValueError("Anonymization leak: unix ms timestamp")
    hit = _TICKER_RE.search(raw)
    if hit:
        raise ValueError(f"Anonymization leak: ticker {hit.group(0)!r}")
