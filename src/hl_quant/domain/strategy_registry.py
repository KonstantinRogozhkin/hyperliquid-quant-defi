"""Single Source of Truth (SSOT) for strategy / sleeve metadata.

Pure domain module (stdlib only, zero I/O). Before this registry existed, strategy metadata
was spread across a dozen hand-maintained module dictionaries (display names, mandates,
artifact folders, state files, carry-sleeve lists, execution modes, API route aliases).
Those legacy constants remain importable under their old names, but their values are now
*derived* from :data:`STRATEGY_REGISTRY` through the view builders at the bottom of this
module.

Strategy ids live in several historical namespaces; :class:`StrategySpec` records each of
them explicitly instead of guessing:

- ``id`` — canonical diagnostics id (target of ``diagnostics.standards.canonical_strategy_id``),
  also the key of ``_STRATEGY_FOLDERS`` / ``STRATEGY_STATE_FILES`` / ``CARRY_SLEEVE_NAMES``;
- ``analytics_id`` — leaderboard / ``/api/v1/strategies/{id}`` id (keys of ``STRATEGY_NAMES``
  and ``STRATEGY_MANDATES``), e.g. ``spot_perp`` for ``spot_perp_paper``;
- ``artifact_key`` — key of the API ``ARTIFACT_FILES`` map, e.g. ``metamodel_paper``.

Legacy views keep their exact historical key order (``/api/v1/*`` JSON payloads, the
frontend and tests depend on it): each order-sensitive view has a frozen ``_LEGACY_*_ORDER``
tuple; members missing from it (newly registered strategies) are appended in registry order.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, fields
from typing import Any, Literal, TypeVar

__all__ = [
    "StrategyMode",
    "StrategyEngine",
    "PAPER_SLEEVE_ENGINES",
    "PAPER_BOOK_ENGINES",
    "MARKET_NEUTRAL_ENGINES",
    "DIRECTIONAL_OR_RV_ENGINES",
    "EVENT_ALPHA_ENGINES",
    "StrategyMandate",
    "StrategySpec",
    "StrategyRegistry",
    "STRATEGY_REGISTRY",
    "strategy_display_names",
    "strategy_mandates",
    "experimental_analytics_ids",
    "telemetry_sleeve_folders",
    "position_spread_state_files",
    "carry_sleeve_ids",
    "strategy_mode_overrides",
    "api_route_aliases",
    "updates_route_aliases",
    "artifact_file_entry",
    "paper_book_artifacts",
    "trade_ledgers",
    "summary_metrics_rows",
    "canonical_strategy_names",
    "telemetry_strategy_names",
    "updates_strategy_names",
    "analytics_allocator_sleeves",
    "allocator_tick_dirs",
    "margin_pool_sleeves",
    "strategy_ids_by_engine",
    "xsec_engine_ids",
    "event_alpha_sleeve_ids",
    "directional_or_rv_ids",
    "carry_stress_ids",
    "market_neutral_sleeve_ids",
    "dispersion_stress_ids",
    "analytics_artifact_dirs",
    "engine_of",
]

StrategyMode = Literal["paper", "testnet", "mainnet"]
MarginPool = Literal["hypercore", "cex"]
_V = TypeVar("_V")
_VALID_MODES: frozenset[str] = frozenset({"paper", "testnet", "mainnet"})

# Which engine writes the strategy's state (and therefore which ``state.json`` P&L keys it has):
# - ``carry``: delta-neutral funding / basis carry (spot-perp, cross-dex, CEX-DEX, HIP-3);
# - ``fixed_rate``: Boros fixed-rate funding locks;
# - ``pairs``: zero-beta stat-arb pairs;
# - ``event``: event / settlement micro-alpha;
# - ``xsec``: dollar- and BTC-beta-neutral cross-sectional baskets run by ``hl_xsec_alpha_paper``
#   (the ``xs_*`` sleeves and the promoted alpha pool);
# - ``listing``: short-only new-listing sleeve;
# - ``allocator`` / ``cta`` / ``metamodel`` / ``mm`` / ``execution`` / ``combiner``: everything else.
StrategyEngine = Literal[
    "allocator",
    "carry",
    "fixed_rate",
    "pairs",
    "event",
    "xsec",
    "listing",
    "cta",
    "metamodel",
    "mm",
    "execution",
    "combiner",
    "nmr_hedge",
]
_VALID_ENGINES: frozenset[str] = frozenset(StrategyEngine.__args__)  # type: ignore[attr-defined]
# Paper trading sleeves whose ``state.json`` carries a P&L ledger (funding / price / costs).
PAPER_SLEEVE_ENGINES: frozenset[str] = frozenset({"carry", "fixed_rate", "pairs", "event", "xsec", "listing"})
# Paper books shown by the desk: the sleeves above plus the experimental books run by their own engines.
PAPER_BOOK_ENGINES: frozenset[str] = PAPER_SLEEVE_ENGINES | {"mm"}
# Sleeves that hold hedged (market-neutral) books.
MARKET_NEUTRAL_ENGINES: frozenset[str] = frozenset({"carry", "fixed_rate", "pairs", "event", "xsec"})
# Directional or relative-value books: a cheap losing day is price noise, not fee burn.
DIRECTIONAL_OR_RV_ENGINES: frozenset[str] = frozenset({"xsec", "pairs", "listing"})
# Sleeves that sit flat between trades (event / mean-reversion / cross-sectional alpha).
EVENT_ALPHA_ENGINES: frozenset[str] = frozenset({"pairs", "event", "xsec"})
# ``category`` label of the Prometheus ``hl_strategy_*`` row; Grafana groups by it.
_METRICS_CATEGORY: dict[str, str] = {
    "carry": "Market Neutral",
    "pairs": "Market Neutral",
    "xsec": "Market Neutral",
    "fixed_rate": "Rates",
    "event": "MicroAlpha",
    "listing": "Event Driven",
}


@dataclass(frozen=True, slots=True)
class StrategyMandate:
    """Investor-facing mandate card (``/api/v1/strategies/{id}`` ``mandate`` block)."""

    max_leverage: str
    max_dd_pct: str
    venue_caps: str
    redemption_window_en: str
    redemption_window_ru: str
    fee_structure: str

    def as_dict(self) -> dict[str, Any]:
        """Return a fresh dict in the canonical (field-declaration) key order."""
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass(frozen=True, slots=True)
class StrategySpec:
    """Immutable metadata for one strategy / sleeve."""

    id: str
    engine: StrategyEngine | None = None
    display_name: str | None = None
    analytics_id: str | None = None
    # Legacy ids that canonicalize to ``id`` (diagnostics / telemetry alias maps).
    aliases: tuple[str, ...] = ()
    # Legacy ids that ``/api/v1/strategies/{id}`` routes resolve to ``analytics_id``.
    route_aliases: tuple[str, ...] = ()
    mode: StrategyMode = "paper"
    # Per-alias execution-mode overrides (e.g. ``mm_testnet`` -> ``testnet``).
    alias_modes: tuple[tuple[str, StrategyMode], ...] = ()
    # Data-root-relative artifact folder (e.g. ``hl_hip3_paper``).
    artifact_dir: str | None = None
    artifact_key: str | None = None
    artifact_filename: str = "state.json"
    mandate: StrategyMandate | None = None
    carry_sleeve: bool = False
    telemetry_sleeve: bool = False
    tracks_position_spread: bool = False
    experimental: bool = False
    # Name of the sleeve in the fund allocator's state (one of ``aliases``) where it is not ``id``.
    allocator_name: str | None = None
    # Pool that holds the locked perp margin, for yield-bearing collateral; ``None``: the margin earns nothing.
    margin_pool: MarginPool | None = None
    # The Prometheus row comes from a collector of its own; the other telemetry sleeves share the summary-driven one.
    own_metrics_row: bool = False

    @property
    def allocator_sleeve(self) -> str:
        """Key of the sleeve in ``sleeve_allocations_usd`` and the other allocator maps."""
        return self.allocator_name or self.id

    @property
    def state_file(self) -> str | None:
        """Data-root-relative ``state.json`` path, or ``None`` without an artifact folder."""
        return f"{self.artifact_dir}/state.json" if self.artifact_dir else None

    @property
    def artifact_file(self) -> str | None:
        """Data-root-relative primary artifact path read by the API."""
        return f"{self.artifact_dir}/{self.artifact_filename}" if self.artifact_dir else None


def _is_safe_relative_path(path: str) -> bool:
    if not path or path.startswith(("/", "\\", "~")) or "\\" in path or ":" in path:
        return False
    return all(part not in ("", ".", "..") for part in path.split("/"))


class StrategyRegistry:
    """Immutable, validated, ordered collection of :class:`StrategySpec`."""

    __slots__ = ("_specs", "_by_id", "_by_alias", "_by_analytics_id")

    def __init__(self, specs: Iterable[StrategySpec]) -> None:
        self._specs: tuple[StrategySpec, ...] = tuple(specs)
        self._by_id: dict[str, StrategySpec] = {}
        self._by_alias: dict[str, StrategySpec] = {}
        self._by_analytics_id: dict[str, StrategySpec] = {}
        self._validate_and_index()

    def _validate_and_index(self) -> None:
        errors: list[str] = []
        artifact_dirs: set[str] = set()
        artifact_keys: set[str] = set()
        route_aliases: set[str] = set()
        for spec in self._specs:
            if not spec.id or spec.id != spec.id.strip().lower():
                errors.append(f"invalid strategy id {spec.id!r}")
            if spec.id in self._by_id:
                errors.append(f"duplicate strategy id {spec.id!r}")
            self._by_id[spec.id] = spec
            if spec.mode not in _VALID_MODES:
                errors.append(f"{spec.id}: invalid mode {spec.mode!r}")
            if spec.engine not in _VALID_ENGINES:
                errors.append(f"{spec.id}: engine must be one of {sorted(_VALID_ENGINES)}, got {spec.engine!r}")
            elif spec.engine in PAPER_SLEEVE_ENGINES and spec.artifact_dir is None:
                errors.append(f"{spec.id}: paper sleeve engine {spec.engine!r} requires artifact_dir")
            for alias in spec.aliases:
                if alias in self._by_alias:
                    errors.append(f"{spec.id}: duplicate alias {alias!r}")
                self._by_alias[alias] = spec
            if spec.allocator_name is not None and spec.allocator_name not in spec.aliases:
                errors.append(f"{spec.id}: allocator_name {spec.allocator_name!r} is not an alias")
            if spec.margin_pool not in (None, "hypercore", "cex"):
                errors.append(f"{spec.id}: invalid margin pool {spec.margin_pool!r}")
            for alias, mode in spec.alias_modes:
                if alias not in spec.aliases:
                    errors.append(f"{spec.id}: alias_modes key {alias!r} is not an alias")
                if mode not in _VALID_MODES:
                    errors.append(f"{spec.id}: invalid alias mode {mode!r}")
            if spec.analytics_id is not None:
                if spec.analytics_id in self._by_analytics_id:
                    errors.append(f"duplicate analytics id {spec.analytics_id!r}")
                self._by_analytics_id[spec.analytics_id] = spec
                if not spec.display_name:
                    errors.append(f"{spec.id}: analytics_id requires display_name")
            elif spec.display_name is not None or spec.mandate is not None or spec.route_aliases:
                errors.append(f"{spec.id}: display_name/mandate/route_aliases require analytics_id")
            for alias in spec.route_aliases:
                if alias in route_aliases:
                    errors.append(f"{spec.id}: duplicate route alias {alias!r}")
                route_aliases.add(alias)
            if spec.artifact_key is not None:
                if spec.artifact_key in artifact_keys:
                    errors.append(f"duplicate artifact key {spec.artifact_key!r}")
                artifact_keys.add(spec.artifact_key)
            if spec.artifact_dir is None:
                if spec.artifact_key or spec.telemetry_sleeve or spec.tracks_position_spread:
                    errors.append(f"{spec.id}: artifact_key/telemetry/position-spread require artifact_dir")
            else:
                if spec.artifact_dir in artifact_dirs:  # one book's trades and P&L would count twice
                    errors.append(f"{spec.id}: duplicate artifact dir {spec.artifact_dir!r}")
                artifact_dirs.add(spec.artifact_dir)
                for path in (spec.artifact_dir, spec.artifact_file or ""):
                    if not _is_safe_relative_path(path):
                        errors.append(f"{spec.id}: unsafe artifact path {path!r}")
        if spec_alias_clash := sorted(set(self._by_alias) & set(self._by_id)):
            errors.append(f"aliases collide with strategy ids: {spec_alias_clash}")
        if route_clash := sorted(route_aliases & set(self._by_analytics_id)):
            errors.append(f"route aliases collide with analytics ids: {route_clash}")
        if errors:
            raise ValueError("Invalid strategy registry:\n" + "\n".join(errors))

    # ------------------------------------------------------------------ lookups

    def __iter__(self) -> Iterator[StrategySpec]:
        return iter(self._specs)

    def __len__(self) -> int:
        return len(self._specs)

    def __contains__(self, strategy_id: object) -> bool:
        return isinstance(strategy_id, str) and strategy_id in self._by_id

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(spec.id for spec in self._specs)

    def get(self, strategy_id: str) -> StrategySpec:
        """Return the spec for a canonical id (``KeyError`` if unknown)."""
        return self._by_id[strategy_id]

    def find(self, strategy_id: str) -> StrategySpec | None:
        """Return the spec for a canonical id, or ``None``."""
        return self._by_id.get(strategy_id)

    def by_alias(self, alias: str) -> StrategySpec | None:
        """Return the spec owning a legacy alias, or ``None``."""
        return self._by_alias.get(alias)

    def by_analytics_id(self, analytics_id: str) -> StrategySpec | None:
        """Return the spec for a leaderboard / analytics id, or ``None``."""
        return self._by_analytics_id.get(analytics_id)

    def resolve(self, raw: str | None) -> StrategySpec | None:
        """Resolve a raw id (canonical id or alias, case/whitespace-insensitive)."""
        key = str(raw or "").strip().lower()
        if not key:
            return None
        return self._by_id.get(key) or self._by_alias.get(key)


# --------------------------------------------------------------------------- Registry data
#
# Declaration order == ``STRATEGY_NAMES`` order (leaderboard order); specs without an
# analytics id are appended at the end.

STRATEGY_REGISTRY = StrategyRegistry(
    (
        StrategySpec(
            id="autopilot",
            engine="allocator",
            display_name="Capital Autopilot",
            analytics_id="autopilot",
            aliases=("autopilot_allocator",),
            artifact_dir="hl_autopilot",
            artifact_key="autopilot",
            tracks_position_spread=True,
            mandate=StrategyMandate(
                max_leverage="1.5x (weighted)",
                max_dd_pct="5.0% (global circuit breaker)",
                # Mirrors config/portfolios/autopilot.yaml (checked by tests/test_audit_dec24_payback.py).
                venue_caps="Yield Stack 40% · Tier-0 floor 5% · XS total <=20% · Crisis CTA <=2% · Single Sleeve <=30%",
                redemption_window_en="T+0 (Tier-0 + cash) / T+1h (perps) / T+4d (HLP + Boros)",
                redemption_window_ru="T+0 (Tier-0 + кэш) / T+1ч (перпы) / T+4д (HLP + Boros)",
                fee_structure="1% annual mgmt + 10% HWM perf fee (quarterly)",
            ),
        ),
        StrategySpec(
            id="spot_perp_paper",
            engine="carry",
            display_name="HyperCore Spot+Perp (+HLP Sweep)",
            analytics_id="spot_perp",
            aliases=("spot_perp", "spot_perp_hlp"),
            route_aliases=("spot_perp_paper",),
            artifact_dir="hl_spot_perp_paper",
            artifact_key="spot_perp_paper",
            carry_sleeve=True,
            telemetry_sleeve=True,
            own_metrics_row=True,
            tracks_position_spread=True,
            mandate=StrategyMandate(
                max_leverage="2.0x Large / 1.5x Mid / 1.25x Small",
                max_dd_pct="5.0%",
                venue_caps="HyperCore Spot + Perp + 10% HLP + Boros Fixed Lock",
                redemption_window_en="T+1h (or T+4d if Boros fixed-rate locked)",
                redemption_window_ru="T+1ч (или T+4д при активном локе Boros)",
                fee_structure="1% mgmt + 20% perf",
            ),
        ),
        StrategySpec(
            id="cross_dex_paper",
            engine="carry",
            display_name="Cross-DEX (HL×Lighter×Ext)",
            analytics_id="cross_dex",
            aliases=("cross_dex",),
            route_aliases=("cross_dex_paper",),
            artifact_dir="hl_cross_dex_paper",
            artifact_key="cross_dex_paper",
            carry_sleeve=True,
            telemetry_sleeve=True,
            own_metrics_row=True,
            tracks_position_spread=True,
            mandate=StrategyMandate(
                max_leverage="2.0x per leg",
                max_dd_pct="5.0%",
                venue_caps="Hyperliquid x Lighter x Extended (L2 <=5 bps)",
                redemption_window_en="T+1h liquid unwind",
                redemption_window_ru="T+1ч ликвидное закрытие",
                fee_structure="1% mgmt + 20% perf",
            ),
        ),
        StrategySpec(
            id="cex_dex_paper",
            engine="carry",
            margin_pool="cex",
            display_name="CEX×DEX Multi-Venue (HL×OKX/Bybit/Bin)",
            analytics_id="cex_dex_paper",
            aliases=("cex_dex",),
            artifact_dir="hl_cex_dex_paper",
            artifact_key="cex_dex_paper",
            carry_sleeve=True,
            telemetry_sleeve=True,
            own_metrics_row=True,
            tracks_position_spread=True,
            mandate=StrategyMandate(
                max_leverage="3.0x per leg, 2.0x on coins close to their liquidation at 3x",
                max_dd_pct="5.0%",
                venue_caps="<=25% margin per single CEX (OKX / Bybit / Binance)",
                redemption_window_en="T+1h multi-venue unwind",
                redemption_window_ru="T+1ч мультибиржевое закрытие",
                fee_structure="1% mgmt + 20% perf",
            ),
        ),
        StrategySpec(
            id="stat_arb_paper",
            engine="pairs",
            margin_pool="hypercore",
            display_name="Stat-Arb Pairs (Zero-Beta)",
            analytics_id="stat_arb_paper",
            aliases=("stat_arb", "stat_arb_exit_monitor"),
            artifact_dir="hl_stat_arb_paper",
            artifact_key="stat_arb_paper",
            telemetry_sleeve=True,
            own_metrics_row=True,
            tracks_position_spread=True,
            mandate=StrategyMandate(
                max_leverage="2.0x per leg",
                max_dd_pct="5.0%",
                venue_caps="Zero-beta HyperCore pairs (<=4 concurrent pairs)",
                redemption_window_en="T+1h pair unwind",
                redemption_window_ru="T+1ч закрытие пар",
                fee_structure="1% mgmt + 20% perf",
            ),
        ),
        StrategySpec(
            id="hip3_paper",
            engine="carry",
            display_name="HIP-3 Growth Split-Margin",
            analytics_id="hip3_paper",
            aliases=("hip3", "hip3_carry"),
            artifact_dir="hl_hip3_paper",
            artifact_key="hip3_paper",
            carry_sleeve=True,
            telemetry_sleeve=True,
            own_metrics_row=True,
            tracks_position_spread=True,
            mandate=StrategyMandate(
                max_leverage="2.0x split-margin",
                max_dd_pct="5.0%",
                venue_caps="Clean HIP-3 cross-builder pairs (<=35 bps oracle div exit)",
                redemption_window_en="T+1h builder unwind",
                redemption_window_ru="T+1ч закрытие HIP-3",
                fee_structure="1% mgmt + 20% perf",
            ),
        ),
        StrategySpec(
            id="boros_paper",
            engine="fixed_rate",
            display_name="Pendle Boros YU Paper",
            analytics_id="boros_paper",
            aliases=("boros", "boros_yu"),
            artifact_dir="hl_boros_paper",
            artifact_key="boros_paper",
            telemetry_sleeve=True,
            mandate=StrategyMandate(
                max_leverage="4.0x YU notional (25% margin lock)",
                max_dd_pct="5.0%",
                venue_caps="Pendle Boros fixed-rate YU x HyperCore / CEX perps (OI >= $100k, 24h Vol >= $10k)",
                redemption_window_en="T+1h liquid close (or hold to TTM maturity)",
                redemption_window_ru="T+1ч ликвидное закрытие (или до экспирации TTM)",
                fee_structure="1% mgmt + 20% perf",
            ),
        ),
        StrategySpec(
            id="micro_alpha_paper",
            engine="event",
            margin_pool="hypercore",
            display_name="Micro-Alpha (:00 + H2)",
            analytics_id="micro_alpha_paper",
            aliases=("micro_alpha",),
            artifact_dir="hl_micro_alpha_paper",
            artifact_key="micro_alpha_paper",
            telemetry_sleeve=True,
            mandate=StrategyMandate(
                max_leverage="1.5x gross (4.0x margin)",
                max_dd_pct="5.0%",
                venue_caps="HyperCore :00 funding settlement capture + H2 liquidation bounce (BTC-beta hedged)",
                redemption_window_en="T+1h intraday unwind",
                redemption_window_ru="T+1ч внутридневное закрытие",
                fee_structure="1% mgmt + 20% perf",
            ),
        ),
        StrategySpec(
            id="xsec_alpha_paper",
            engine="xsec",
            margin_pool="hypercore",
            display_name="Cross-Sectional 24h Reversal (HyperCore)",
            analytics_id="xsec_alpha_paper",
            aliases=("xsec_alpha",),
            artifact_dir="hl_xsec_alpha_paper",
            artifact_key="xsec_alpha_paper",
            telemetry_sleeve=True,
            mandate=StrategyMandate(
                max_leverage="1.5x gross (2.0x hard cap)",
                max_dd_pct="6.0% half-lev / 12.0% halt",
                venue_caps="Ultra-liquid HyperCore perps (OI>=$10M, Vol>=$10M, <=1% OI/coin, BTC-beta neutral)",
                redemption_window_en="T+1h liquid basket unwind",
                redemption_window_ru="T+1ч ликвидное закрытие корзины",
                fee_structure="1% mgmt + 20% perf",
            ),
        ),
        StrategySpec(
            id="xs_funding_shock_paper",
            engine="xsec",
            margin_pool="hypercore",
            display_name="Cross-Sectional Funding-Shock (LIQ30)",
            analytics_id="xs_funding_shock_paper",
            aliases=("xs_funding_shock",),
            artifact_dir="hl_xs_funding_shock_paper",
            artifact_key="xs_funding_shock_paper",
            telemetry_sleeve=True,
            mandate=StrategyMandate(
                max_leverage="1.5x gross (2.0x hard cap)",
                max_dd_pct="8.0% half-lev / 12.0% halt",
                venue_caps=(
                    "Liquid HyperCore LIQ30 perps (OI>=$6M, Vol>=$5M, <=1% OI/coin, hourly zero-phase EMA, "
                    "BTC-beta neutral)"
                ),
                redemption_window_en="T+1h liquid basket unwind",
                redemption_window_ru="T+1ч ликвидное закрытие корзины",
                fee_structure="1% mgmt + 20% perf",
            ),
        ),
        StrategySpec(
            id="xs_session_vol_paper",
            engine="xsec",
            margin_pool="hypercore",
            display_name="Cross-Sectional US-Session + Vol-Surge (LIQ30)",
            analytics_id="xs_session_vol_paper",
            aliases=("xs_session_vol",),
            artifact_dir="hl_xs_session_vol_paper",
            artifact_key="xs_session_vol_paper",
            telemetry_sleeve=True,
            mandate=StrategyMandate(
                max_leverage="1.5x gross (2.0x hard cap)",
                max_dd_pct="8.0% half-lev / 12.0% halt",
                venue_caps=(
                    "Liquid HyperCore LIQ30 perps (50% 14d US 13-21 UTC BTC-resid + 50% 12h/168h Vol-Surge, "
                    "Deribit DVOL spike guard, <=1% OI/coin, BTC-beta neutral)"
                ),
                redemption_window_en="T+1h liquid basket unwind",
                redemption_window_ru="T+1ч ликвидное закрытие корзины",
                fee_structure="1% mgmt + 20% perf",
            ),
        ),
        StrategySpec(
            id="xs_clv_pressure_paper",
            engine="xsec",
            margin_pool="hypercore",
            display_name="Cross-Sectional CLV-14 Bar-Pressure (LIQ30)",
            analytics_id="xs_clv_pressure_paper",
            aliases=("xs_clv_pressure",),
            artifact_dir="hl_xs_clv_pressure_paper",
            artifact_key="xs_clv_pressure_paper",
            telemetry_sleeve=True,
            mandate=StrategyMandate(
                max_leverage="1.25x gross (2.0x hard cap)",
                max_dd_pct="8.0% half-lev / 12.0% halt",
                venue_caps=(
                    "Liquid HyperCore LIQ30 perps (14d unweighted CLV rank [-1,+1], <=1% OI/coin, BTC-beta neutral)"
                ),
                redemption_window_en="T+1h liquid basket unwind",
                redemption_window_ru="T+1ч ликвидное закрытие корзины",
                fee_structure="1% mgmt + 20% perf",
            ),
        ),
        StrategySpec(
            id="xs_funding_vr_paper",
            engine="xsec",
            margin_pool="hypercore",
            display_name="Cross-Sectional Funding-Vol + VarRatio (LIQ30)",
            analytics_id="xs_funding_vr_paper",
            aliases=("xs_funding_vr",),
            artifact_dir="hl_xs_funding_vr_paper",
            artifact_key="xs_funding_vr_paper",
            telemetry_sleeve=True,
            mandate=StrategyMandate(
                max_leverage="1.5x gross (2.0x hard cap)",
                max_dd_pct="8.0% half-lev / 12.0% halt",
                venue_caps=(
                    "Liquid HyperCore LIQ30 perps (50% 30d Spot-vs-Perp Funding Decoupling + 50% 14d "
                    "Multi-Horizon Variance Ratio, <=1% OI/coin, BTC-beta neutral)"
                ),
                redemption_window_en="T+1h liquid basket unwind",
                redemption_window_ru="T+1ч ликвидное закрытие корзины",
                fee_structure="1% mgmt + 20% perf",
            ),
        ),
        StrategySpec(
            id="listing_short_paper",
            engine="listing",
            display_name="New-Listing Short (BTC-beta hedged)",
            analytics_id="listing_short_paper",
            aliases=("listing_short",),
            artifact_dir="hl_listing_short_paper",
            artifact_key="listing_short_paper",
            telemetry_sleeve=True,
            experimental=True,
            mandate=StrategyMandate(
                max_leverage="1.5x gross (6 slots x [10% short + 15% BTC hedge])",
                max_dd_pct="25.0% entry halt / +100% per-position catastrophe stop",
                venue_caps=(
                    "New HyperCore main-dex perps with day 0-1 volume >= $20M, 30d hold, beta=1.5 BTC hedge "
                    "(0% Autopilot allocation until 6+ closed paper trades)"
                ),
                redemption_window_en="T+1h liquid unwind (Observation)",
                redemption_window_ru="T+1ч ликвидное закрытие (Наблюдение)",
                fee_structure="1% mgmt + 20% perf",
            ),
        ),
        StrategySpec(
            id="promoted_alpha_pool_paper",
            engine="xsec",
            margin_pool="hypercore",
            display_name="Promoted Neutral Alpha Pool (Sandbox)",
            analytics_id="promoted_alpha_pool_paper",
            aliases=("promoted_alpha_pool",),
            artifact_dir="hl_promoted_alpha_pool_paper",
            artifact_key="promoted_alpha_pool_paper",
            telemetry_sleeve=True,
            experimental=True,
            mandate=StrategyMandate(
                max_leverage="1.5x gross (0.75x long + 0.75x short, BTC-beta neutral)",
                max_dd_pct="8.0% half-lev / 12.0% halt (per-model auto-quarantine at -6.0% DD)",
                venue_caps=(
                    "Daily-replenished orthogonal neutral alpha pool (8-feature isolated sandbox, <=12% coin cap, "
                    "<=1% OI/coin; 0% Sandbox observation until Forward Judge)"
                ),
                redemption_window_en="T+1h liquid basket unwind (Sandbox Pool)",
                redemption_window_ru="T+1ч ликвидное закрытие корзины (Пул Полигона)",
                fee_structure="1% mgmt + 20% perf",
            ),
        ),
        StrategySpec(
            id="crisis_cta",
            engine="cta",
            margin_pool="hypercore",
            display_name="Crisis-Alpha CTA (TSMOM)",
            analytics_id="crisis_cta",
            mandate=StrategyMandate(
                max_leverage="1.5x gross (<=10% of Autopilot NAV)",
                max_dd_pct="10.0% (trailing stop + -3.0σ squeeze guard)",
                venue_caps="HyperCore TSMOM trend-following (BTC · ETH · SOL · HYPE · PAXG · HIP-3 RWA)",
                redemption_window_en="T+1h liquid perp unwind",
                redemption_window_ru="T+1ч ликвидное закрытие перпов",
                fee_structure="Internal Autopilot Sleeve (0% standalone fee)",
            ),
        ),
        StrategySpec(
            id="metamodel",
            engine="metamodel",
            allocator_name="metamodel_paper",
            display_name="6-Family Metamodel (Obs)",
            analytics_id="metamodel",
            aliases=("metamodel_paper",),
            route_aliases=("metamodel_paper",),
            artifact_dir="hl_metamodel",
            artifact_key="metamodel_paper",
            experimental=True,
            mandate=StrategyMandate(
                max_leverage="2.0x",
                max_dd_pct="5.0% (Observation-only unless Sharpe >= 0.50)",
                venue_caps="Hyperliquid x CEX shadow ledger (5 bps BBO drag)",
                redemption_window_en="T+1h (Observation)",
                redemption_window_ru="T+1ч (Наблюдение)",
                fee_structure="1% mgmt + 20% perf",
            ),
        ),
        StrategySpec(
            id="testnet_alo",
            engine="execution",
            display_name="Live Testnet ALO",
            analytics_id="testnet_alo_live",
            aliases=("testnet_alo_live", "testnet_executor"),
            mode="testnet",
            experimental=True,
            mandate=StrategyMandate(
                max_leverage="1.5x",
                max_dd_pct="5.0% kill-switch / 10.0% capital floor",
                venue_caps="Hyperliquid Testnet ALO post-only (hard-pinned)",
                redemption_window_en="T+1h Testnet flatten",
                redemption_window_ru="T+1ч закрытие Testnet",
                fee_structure="Live Testnet ALO (0% fees)",
            ),
        ),
        StrategySpec(
            id="mm_as",
            engine="mm",
            allocator_name="mm_as_sleeve",
            display_name="Paper MM Queue (AS)",
            analytics_id="mm_paper_queue",
            aliases=("mm_as_sleeve", "mm_paper_queue", "mm_testnet"),
            route_aliases=("mm_as", "mm_as_sleeve"),
            alias_modes=(("mm_testnet", "testnet"),),
            artifact_dir="hl_mm_paper_queue",
            artifact_key="mm_paper_queue",
            artifact_filename="summary.json",
            experimental=True,
            mandate=StrategyMandate(
                max_leverage="1.0x ($100 max inventory / coin)",
                max_dd_pct="5.0% (high-volatility & wide-spread circuit breakers)",
                venue_caps="HyperCore L2 ALO Queue (BTC · ETH · SOL · HYPE, non-adverse κ)",
                redemption_window_en="T+15m passive queue flatten",
                redemption_window_ru="T+15м закрытие котировок MM",
                fee_structure="Paper MM Queue (1.5 bps maker fee + calibrated adverse selection)",
            ),
        ),
        StrategySpec(
            id="xs_meta_combiner",
            engine="combiner",
            artifact_dir="hl_xs_meta_combiner",
            artifact_key="xs_meta_combiner",
        ),
        StrategySpec(
            id="options_vrp_paper",
            engine="mm",
            margin_pool="hypercore",
            display_name="Options VRP (BTC/ETH Winged Iron Condor)",
            analytics_id="options_vrp_paper",
            artifact_dir="hl_options_vrp_paper",
            artifact_key="options_vrp_paper",
            experimental=True,
            mandate=StrategyMandate(
                max_leverage="8% of NAV at risk across condors (defined-risk wings, short legs ~2.6x NAV)",
                max_dd_pct="5.0% hard trailing DD stop",
                venue_caps="Deribit 1-7 DTE Options + Hyperliquid Perp Delta Hedge",
                redemption_window_en="Daily mark-to-market / T+1 flatten",
                redemption_window_ru="Ежедневная переоценка / T+1 закрытие",
                fee_structure="Paper (3 bps option notional, 1.5 bps Friday delivery + 1.5 bps perp hedge)",
            ),
        ),
        StrategySpec(
            id="hip3_tradfi_mm_paper",
            engine="mm",
            margin_pool="hypercore",
            display_name="HIP-3 TradFi Equity Perps Maker MM",
            analytics_id="hip3_tradfi_mm_paper",
            artifact_dir="hl_hip3_tradfi_mm_paper",
            artifact_key="hip3_tradfi_mm_paper",
            experimental=True,
            mandate=StrategyMandate(
                max_leverage="2.0x gross leverage cap (25% per symbol)",
                max_dd_pct="10.0% hard trailing DD stop",
                venue_caps="HIP-3 Growth Mode DEXes (xyz · io · para)",
                redemption_window_en="T+15m passive quote flatten",
                redemption_window_ru="T+15м закрытие котировок MM",
                fee_structure="Paper (0.30 bps Growth Mode maker fee + adverse selection)",
            ),
        ),
        StrategySpec(
            id="hip3_equity_rv_paper",
            engine="mm",
            margin_pool="hypercore",
            display_name="HIP-3 Equity/RWA Sector-Neutral RV",
            analytics_id="hip3_equity_rv_paper",
            artifact_dir="hl_hip3_equity_rv_paper",
            artifact_key="hip3_equity_rv_paper",
            experimental=True,
            mandate=StrategyMandate(
                max_leverage="2.1x gross leverage cap (15% per symbol)",
                max_dd_pct="6.0% hard trailing DD stop",
                venue_caps="HIP-3 xyz clusters (Semis · Tech · Macro · Crypto-Proxy)",
                redemption_window_en="T+1h hourly mark / rebalance",
                redemption_window_ru="T+1ч переоценка / ребаланс",
                fee_structure="Paper (0.30 bps Growth Mode maker fee + 2.5 bps slippage)",
            ),
        ),
        StrategySpec(
            id="cex_dex_basis_paper",
            engine="mm",
            margin_pool="cex",
            display_name="CEX×DEX Basis Dislocation MR",
            analytics_id="cex_dex_basis_paper",
            artifact_dir="hl_cex_dex_basis_paper",
            artifact_key="cex_dex_basis_paper",
            experimental=True,
            mandate=StrategyMandate(
                max_leverage="3.0x per leg (max 4 pairs, 2 per CEX venue)",
                max_dd_pct="5.0% hard trailing DD stop",
                venue_caps="Hyperliquid vs 9 CEX venues (|basis| >= 15 bps entry, <= 4 bps exit)",
                redemption_window_en="T+1h convergence / 24h time-stop, 72h while the carry pays",
                redemption_window_ru="T+1ч схождение / 24ч тайм-стоп, 72ч пока платит фандинг",
                fee_structure="Paper (Hyperliquid maker + CEX taker fees, 2 bps slippage)",
            ),
        ),
        StrategySpec(
            id="crowding_fade_paper",
            engine="mm",
            margin_pool="hypercore",
            display_name="HL Positioning Crowding Fade",
            analytics_id="crowding_fade_paper",
            artifact_dir="hl_crowding_fade_paper",
            artifact_key="crowding_fade_paper",
            experimental=True,
            mandate=StrategyMandate(
                max_leverage="1.5x gross leverage cap (10% per coin)",
                max_dd_pct="6.0% hard trailing DD stop",
                venue_caps="Top-40 liquid Hyperliquid native perps (dollar-neutral)",
                redemption_window_en="T+1h mark / 4h rebalance",
                redemption_window_ru="T+1ч переоценка / 4ч ребаланс",
                fee_structure="Paper (1.5 bps maker fee + 2.0 bps slippage)",
            ),
        ),
        StrategySpec(
            id="hlp_flow_liq_paper",
            engine="mm",
            margin_pool="hypercore",
            display_name="HLP Flow & Liq-Wall Magnet",
            analytics_id="hlp_flow_liq_paper",
            artifact_dir="hl_hlp_flow_liq_paper",
            artifact_key="hlp_flow_liq_paper",
            experimental=True,
            mandate=StrategyMandate(
                max_leverage="1.2x gross leverage cap (12% per coin)",
                max_dd_pct="5.0% hard trailing DD stop",
                venue_caps="Hyperliquid native perps (H5 HLP skew + H2 liq wall + H6 stress gate)",
                redemption_window_en="T+1h rebalance / instant toxic-flow stand-down",
                redemption_window_ru="T+1ч ребаланс / мгновенный выход при токсичном потоке",
                fee_structure="Paper (1.5 bps maker fee + 2.0 bps slippage)",
            ),
        ),
        StrategySpec(
            id="nmr_hedge_paper",
            engine="nmr_hedge",
            display_name="Counter-NMR Hedge (Bybit UTA + HL Bear CTA)",
            analytics_id="nmr_hedge_paper",
            aliases=("nmr_hedge",),
            route_aliases=("nmr_hedge",),
            artifact_dir="hl_nmr_hedge",
            artifact_key="nmr_hedge_paper",
            experimental=False,
            mandate=StrategyMandate(
                max_leverage="1.0x NMR hedge + Bear CTA capped by venue headroom",
                max_dd_pct="Bybit equity floor stop-out + independent venue liquidation guard",
                venue_caps="Numerai Spot NMR (112.16) · Bybit UTA (funding-gated NMR/proxy) · Hyperliquid Bear CTA (BTC/ETH/SOL)",
                redemption_window_en="4h paper rebalance (30-day forward gate)",
                redemption_window_ru="Ребаланс раз в 4ч (бумажный тест 30 дней)",
                fee_structure="Paper (10 bps roundtrip + live 4h/8h funding)",
            ),
        ),
        StrategySpec(
            id="nmr_hedge_v3_paper",
            engine="nmr_hedge",
            display_name="Counter-NMR V3 (Margin Reserve)",
            analytics_id="nmr_hedge_v3_paper",
            artifact_dir="hl_nmr_hedge_v3",
            artifact_key="nmr_hedge_v3_paper",
            experimental=True,
            mandate=StrategyMandate(
                max_leverage="NMR/proxy shorts sized from the Bybit equity above the floor + Bear CTA capped by venue headroom",
                max_dd_pct="Shrinks with the Bybit margin reserve; equity floor stop-out as the last resort",
                venue_caps="Numerai Spot NMR (112.16) · Bybit UTA (funding-gated NMR/proxy) · Hyperliquid Bear CTA (BTC/ETH/SOL)",
                redemption_window_en="4h paper rebalance (30-day forward gate)",
                redemption_window_ru="Ребаланс раз в 4ч (бумажный тест 30 дней)",
                fee_structure="Paper (10 bps roundtrip + live 4h/8h funding)",
            ),
        ),
    )
)


# --------------------------------------------------------------------------- Legacy view orders
#
# Frozen historical key orders of the legacy constants (canonical strategy ids, or alias keys
# for the route-alias views). Never reorder: JSON payload key order depends on them.

_LEGACY_MANDATE_ORDER: tuple[str, ...] = (
    "autopilot",
    "spot_perp_paper",
    "cross_dex_paper",
    "cex_dex_paper",
    "stat_arb_paper",
    "xsec_alpha_paper",
    "xs_funding_shock_paper",
    "xs_session_vol_paper",
    "xs_clv_pressure_paper",
    "xs_funding_vr_paper",
    "listing_short_paper",
    "promoted_alpha_pool_paper",
    "hip3_paper",
    "boros_paper",
    "micro_alpha_paper",
    "crisis_cta",
    "metamodel",
    "testnet_alo",
    "mm_as",
)
_LEGACY_TELEMETRY_FOLDER_ORDER: tuple[str, ...] = (
    "spot_perp_paper",
    "cross_dex_paper",
    "cex_dex_paper",
    "hip3_paper",
    "stat_arb_paper",
    "boros_paper",
    "micro_alpha_paper",
    "xsec_alpha_paper",
    "xs_funding_shock_paper",
    "xs_session_vol_paper",
    "xs_clv_pressure_paper",
    "xs_funding_vr_paper",
    "listing_short_paper",
    "promoted_alpha_pool_paper",
)
_LEGACY_POSITION_SPREAD_ORDER: tuple[str, ...] = (
    "hip3_paper",
    "cex_dex_paper",
    "cross_dex_paper",
    "stat_arb_paper",
    "spot_perp_paper",
    "autopilot",
)
_LEGACY_CARRY_SLEEVE_ORDER: tuple[str, ...] = (
    "spot_perp_paper",
    "cross_dex_paper",
    "hip3_paper",
    "cex_dex_paper",
)
_LEGACY_MARKET_NEUTRAL_ORDER: tuple[str, ...] = (
    "spot_perp_paper",
    "cross_dex_paper",
    "cex_dex_paper",
    "hip3_paper",
    "stat_arb_paper",
    "boros_paper",
    "micro_alpha_paper",
    "xsec_alpha_paper",
    "xs_funding_shock_paper",
    "xs_session_vol_paper",
    "xs_clv_pressure_paper",
    "xs_funding_vr_paper",
)
_LEGACY_DISPERSION_STRESS_ORDER: tuple[str, ...] = (
    "xsec_alpha_paper",
    "xs_funding_shock_paper",
    "xs_session_vol_paper",
    "xs_clv_pressure_paper",
    "xs_funding_vr_paper",
    "stat_arb_paper",
    "listing_short_paper",
)
_LEGACY_API_ROUTE_ALIAS_ORDER: tuple[str, ...] = (
    "mm_as",
    "mm_as_sleeve",
    "spot_perp_paper",
    "cross_dex_paper",
    "metamodel_paper",
)
_LEGACY_UPDATES_ROUTE_ALIAS_ORDER: tuple[str, ...] = (
    "spot_perp_paper",
    "cross_dex_paper",
    "metamodel_paper",
    "mm_as_sleeve",
    "mm_as",
)


def _apply_legacy_order(items: list[tuple[str, _V]], legacy_order: tuple[str, ...]) -> list[tuple[str, _V]]:
    """Order ``(key, value)`` pairs by ``legacy_order``; unlisted keys follow in registry order."""
    by_key = dict(items)
    unknown = [key for key in legacy_order if key not in by_key]
    if unknown or len(set(legacy_order)) != len(legacy_order):
        raise ValueError(f"legacy order lists non-member or duplicate keys: {unknown or legacy_order}")
    listed = set(legacy_order)
    return [(key, by_key[key]) for key in legacy_order] + [(k, v) for k, v in items if k not in listed]


def _route_alias_pairs(registry: StrategyRegistry) -> list[tuple[str, str]]:
    return [
        (alias, analytics_id)
        for spec in registry
        if (analytics_id := spec.analytics_id) is not None
        for alias in spec.route_aliases
    ]


# --------------------------------------------------------------------------- Legacy views


def strategy_display_names(registry: StrategyRegistry = STRATEGY_REGISTRY) -> dict[str, str]:
    """``hl_analytics_risk.STRATEGY_NAMES``: analytics id -> display name (registry order)."""
    return {
        spec.analytics_id: spec.display_name
        for spec in registry
        if spec.analytics_id is not None and spec.display_name is not None
    }


def strategy_mandates(registry: StrategyRegistry = STRATEGY_REGISTRY) -> dict[str, dict[str, Any]]:
    """``hl_strategy_updates.STRATEGY_MANDATES``: analytics id -> mandate dict."""
    pairs = [
        (spec.id, (spec.analytics_id, spec.mandate))
        for spec in registry
        if spec.mandate is not None and spec.analytics_id is not None
    ]
    return {aid: mandate.as_dict() for _, (aid, mandate) in _apply_legacy_order(pairs, _LEGACY_MANDATE_ORDER)}


def experimental_analytics_ids(registry: StrategyRegistry = STRATEGY_REGISTRY) -> frozenset[str]:
    """``hl_analytics_risk.EXPERIMENTAL_ANALYTICS_IDS``: observation-only analytics ids."""
    return frozenset(spec.analytics_id for spec in registry if spec.experimental and spec.analytics_id is not None)


def telemetry_sleeve_folders(registry: StrategyRegistry = STRATEGY_REGISTRY) -> dict[str, str]:
    """``hl_telemetry_diagnostics._STRATEGY_FOLDERS``: canonical id -> artifact folder."""
    pairs = [(spec.id, spec.artifact_dir) for spec in registry if spec.telemetry_sleeve and spec.artifact_dir]
    return dict(_apply_legacy_order(pairs, _LEGACY_TELEMETRY_FOLDER_ORDER))


def position_spread_state_files(registry: StrategyRegistry = STRATEGY_REGISTRY) -> dict[str, str]:
    """``hl_position_spread.STRATEGY_STATE_FILES``: canonical id -> ``state.json`` path."""
    pairs = [(spec.id, spec.state_file) for spec in registry if spec.tracks_position_spread and spec.state_file]
    return dict(_apply_legacy_order(pairs, _LEGACY_POSITION_SPREAD_ORDER))


def carry_sleeve_ids(registry: StrategyRegistry = STRATEGY_REGISTRY) -> tuple[str, ...]:
    """``scheduler.CARRY_SLEEVE_NAMES``: canonical ids of the paper carry sleeves."""
    pairs = [(spec.id, None) for spec in registry if spec.carry_sleeve]
    return tuple(key for key, _ in _apply_legacy_order(pairs, _LEGACY_CARRY_SLEEVE_ORDER))


def strategy_mode_overrides(registry: StrategyRegistry = STRATEGY_REGISTRY) -> dict[str, str]:
    """Non-paper execution modes keyed by canonical id or alias (``STRATEGY_MODE_MAP`` core)."""
    out: dict[str, str] = {}
    for spec in registry:
        if spec.mode != "paper":
            out[spec.id] = spec.mode
        for alias, mode in spec.alias_modes:
            out[alias] = mode
    return out


def api_route_aliases(registry: StrategyRegistry = STRATEGY_REGISTRY) -> dict[str, str]:
    """``api.app._STRATEGY_ROUTE_ALIASES``: legacy route id -> analytics id."""
    return dict(_apply_legacy_order(_route_alias_pairs(registry), _LEGACY_API_ROUTE_ALIAS_ORDER))


def updates_route_aliases(registry: StrategyRegistry = STRATEGY_REGISTRY) -> dict[str, str]:
    """``hl_strategy_updates.STRATEGY_ID_ALIASES``: legacy route id -> analytics id."""
    return dict(_apply_legacy_order(_route_alias_pairs(registry), _LEGACY_UPDATES_ROUTE_ALIAS_ORDER))


def artifact_file_entry(strategy_id: str, registry: StrategyRegistry = STRATEGY_REGISTRY) -> tuple[str, str]:
    """``(artifact_key, artifact_file)`` pair of a strategy for ``api.app.ARTIFACT_FILES``."""
    spec = registry.get(strategy_id)
    if spec.artifact_key is None or spec.artifact_file is None:
        raise KeyError(f"strategy {strategy_id!r} has no API artifact")
    return spec.artifact_key, spec.artifact_file


def paper_book_artifacts(registry: StrategyRegistry = STRATEGY_REGISTRY) -> dict[str, str]:
    """Paper books of ``/api/v1/overview``: artifact key -> ``state.json`` path.

    The MM queue (``summary.json``) and the allocator, metamodel and combiner states are not books here:
    the overview has its own blocks for them.
    """
    pairs = [
        (spec.id, (spec.artifact_key, spec.artifact_file))
        for spec in registry
        if spec.engine in PAPER_BOOK_ENGINES
        and spec.artifact_filename == "state.json"
        and spec.artifact_key is not None
        and spec.artifact_file is not None
    ]
    return {key: path for _, (key, path) in _apply_legacy_order(pairs, _LEGACY_TELEMETRY_FOLDER_ORDER)}


def trade_ledgers(registry: StrategyRegistry = STRATEGY_REGISTRY) -> dict[str, str]:
    """``hl_activity_log.TRADE_LEDGERS``: analytics id -> ``trades.parquet`` of each telemetry sleeve."""
    return {
        spec.analytics_id: f"{spec.artifact_dir}/trades.parquet"
        for spec in registry
        if spec.telemetry_sleeve and spec.analytics_id is not None and spec.artifact_dir is not None
    }


def summary_metrics_rows(registry: StrategyRegistry = STRATEGY_REGISTRY) -> dict[str, str]:
    """``telemetry.collectors.strategies``: analytics id -> category of the summary-driven Prometheus rows."""
    return {
        spec.analytics_id: _METRICS_CATEGORY[str(spec.engine)]
        for spec in registry
        if spec.telemetry_sleeve and not spec.own_metrics_row and spec.analytics_id is not None
    }


def canonical_strategy_names(registry: StrategyRegistry = STRATEGY_REGISTRY) -> dict[str, str]:
    """``diagnostics.standards.CANONICAL_STRATEGY_MAP`` core: every id and alias -> canonical id.

    The activity log labels a scheduler job with a strategy when the job's name is in this map.
    """
    return {name: spec.id for spec in registry for name in (*spec.aliases, spec.id)}


def telemetry_strategy_names(registry: StrategyRegistry = STRATEGY_REGISTRY) -> dict[str, str]:
    """``diagnostics.telemetry._STRATEGY_ALIASES``: ids and aliases of the telemetry sleeves -> canonical id."""
    return {name: spec.id for spec in registry if spec.telemetry_sleeve for name in (*spec.aliases, spec.id)}


def updates_strategy_names(registry: StrategyRegistry = STRATEGY_REGISTRY) -> dict[str, str]:
    """``hl_strategy_updates.UPDATES_CANONICAL_STRATEGY_ALIASES``: any name -> strategy id of the updates feed.

    The feed names a telemetry sleeve by its canonical id and everything else by its analytics id.
    """
    return {
        name: target
        for spec in registry
        if (target := spec.id if spec.telemetry_sleeve else spec.analytics_id) is not None
        for name in (*spec.aliases, spec.id)
        if name != target
    }


def analytics_allocator_sleeves(registry: StrategyRegistry = STRATEGY_REGISTRY) -> dict[str, str]:
    """Analytics id -> sleeve name in the fund allocator's ``sleeve_allocations_usd``.

    A sleeve the allocator knows under a name of its own is also listed by its canonical id (``mm_as``).
    """
    return {
        name: spec.allocator_sleeve
        for spec in registry
        if spec.analytics_id is not None and (spec.telemetry_sleeve or spec.allocator_name is not None)
        for name in ((spec.analytics_id, spec.id) if spec.allocator_name else (spec.analytics_id,))
    }


def allocator_tick_dirs(registry: StrategyRegistry = STRATEGY_REGISTRY) -> dict[str, str]:
    """Allocator sleeve name -> artifact folder of the books whose return track the fund allocator reads.

    The listing sleeve is not among them: the fund gives it no capital.
    """
    return {
        spec.allocator_sleeve: spec.artifact_dir
        for spec in registry
        if spec.engine in (PAPER_BOOK_ENGINES | {"metamodel"}) - {"listing"} and spec.artifact_dir is not None
    }


def margin_pool_sleeves(pool: MarginPool, registry: StrategyRegistry = STRATEGY_REGISTRY) -> frozenset[str]:
    """Allocator sleeve names whose locked perp margin sits in ``pool``."""
    return frozenset(spec.allocator_sleeve for spec in registry if spec.margin_pool == pool)


# --------------------------------------------------------------------------- Engine views
#
# Strategy sets that used to be hand-maintained literals in analytics / diagnostics / autopilot.
# Deriving them from ``engine`` means a newly registered sleeve lands in every set its engine
# belongs to (the promoted alpha pool, an xsec-engine sleeve, was missing from several).


def strategy_ids_by_engine(*engines: str, registry: StrategyRegistry = STRATEGY_REGISTRY) -> tuple[str, ...]:
    """Canonical ids whose ``engine`` is one of ``engines`` (registry order)."""
    wanted = set(engines)
    unknown = wanted - _VALID_ENGINES
    if unknown:
        raise ValueError(f"unknown engines: {sorted(unknown)}")
    return tuple(spec.id for spec in registry if spec.engine in wanted)


def xsec_engine_ids(registry: StrategyRegistry = STRATEGY_REGISTRY) -> tuple[str, ...]:
    """Sleeves run by ``hl_xsec_alpha_paper`` (``xs_*`` and the promoted alpha pool)."""
    return strategy_ids_by_engine("xsec", registry=registry)


def event_alpha_sleeve_ids(registry: StrategyRegistry = STRATEGY_REGISTRY) -> tuple[str, ...]:
    """``autopilot.config._EVENT_ALPHA_SLEEVES``: sleeves that sit flat between trades."""
    return strategy_ids_by_engine(*EVENT_ALPHA_ENGINES, registry=registry)


def directional_or_rv_ids(registry: StrategyRegistry = STRATEGY_REGISTRY) -> tuple[str, ...]:
    """``diagnostics.doctor._DIRECTIONAL_OR_RV_SLEEVES``: directional / relative-value books."""
    return strategy_ids_by_engine(*DIRECTIONAL_OR_RV_ENGINES, registry=registry)


def carry_stress_ids(registry: StrategyRegistry = STRATEGY_REGISTRY) -> tuple[str, ...]:
    """Funding-carry sleeves (``lookthrough._CARRY_STRESS_SLEEVES`` / ``CARRY_EXCESS_ROE_SLEEVES``)."""
    return strategy_ids_by_engine("carry", "fixed_rate", registry=registry)


def market_neutral_sleeve_ids(registry: StrategyRegistry = STRATEGY_REGISTRY) -> tuple[str, ...]:
    """``diagnostics.doctor._MARKET_NEUTRAL_SLEEVES``: hedged books audited for net delta."""
    pairs = [(sid, None) for sid in strategy_ids_by_engine(*MARKET_NEUTRAL_ENGINES, registry=registry)]
    return tuple(key for key, _ in _apply_legacy_order(pairs, _LEGACY_MARKET_NEUTRAL_ORDER))


def dispersion_stress_ids(registry: StrategyRegistry = STRATEGY_REGISTRY) -> tuple[str, ...]:
    """``lookthrough._DISPERSION_STRESS_SLEEVES``: books hit by a cross-sectional dispersion shock."""
    pairs = [(sid, None) for sid in strategy_ids_by_engine(*DIRECTIONAL_OR_RV_ENGINES, registry=registry)]
    return tuple(key for key, _ in _apply_legacy_order(pairs, _LEGACY_DISPERSION_STRESS_ORDER))


def analytics_artifact_dirs(*engines: str, registry: StrategyRegistry = STRATEGY_REGISTRY) -> dict[str, str]:
    """Leaderboard (analytics) id -> artifact folder for strategies of the given engines."""
    wanted = set(engines)
    unknown = wanted - _VALID_ENGINES
    if unknown:
        raise ValueError(f"unknown engines: {sorted(unknown)}")
    return {
        spec.analytics_id: spec.artifact_dir
        for spec in registry
        if spec.engine in wanted and spec.analytics_id is not None and spec.artifact_dir is not None
    }


def engine_of(strategy_or_analytics_id: str, registry: StrategyRegistry = STRATEGY_REGISTRY) -> str | None:
    """Engine of a canonical id, alias or analytics id, or ``None`` if unknown."""
    spec = registry.resolve(strategy_or_analytics_id) or registry.by_analytics_id(strategy_or_analytics_id)
    return spec.engine if spec is not None else None
