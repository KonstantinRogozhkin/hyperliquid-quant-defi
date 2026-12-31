"""Open-position contract between the paper books (``state.json`` writers) and their readers.

Pure domain module (zero I/O). Every book writes its open positions in its own shape: the xs
baskets key a leg by ``coin`` with ``last_mark_px``, the carry pairs by ``coin`` or
``base_symbol`` with ``leg_notional_usd``, stat-arb by ``pair`` with ``notional_a_usd``, the
Autopilot by sleeve ``name`` with ``allocation_usd``, and so on. Readers used to guess the field
through alias lists (first non-null of ``leg_notional_usd``, ``notional_usd``, ``allocation_usd``,
...), and each reader kept its own lists, so two pages could read one row differently.

Here each book has one :class:`PositionSchema` that names the exact keys its writer uses, chosen
by the strategy registry ``engine`` (or by strategy where the books of one engine differ: the four
carry sleeves). :func:`read_positions` maps a book's source document to :class:`PositionSnapshot`
rows; a book without a schema fails loudly instead of falling into another book's keys. File
reading stays with the callers.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
import math
from typing import Any

from hl_quant.common.num import opt_finite_float
from hl_quant.domain.strategy_registry import STRATEGY_REGISTRY

__all__ = [
    "PositionSchema",
    "PositionSnapshot",
    "cta_position_rows",
    "has_position_schema",
    "is_resting_order",
    "position_rows",
    "position_schema",
    "read_positions",
    "snapshot_rows",
    "to_snapshot",
]


@dataclass(frozen=True, slots=True)
class PositionSnapshot:
    """One open position in the shared schema every page reads.

    ``coins`` are the instruments the position holds (both legs of a pair, none for a fund sleeve
    or a Boros market). ``qty`` is the signed base quantity where the book holds a single
    instrument, ``mark_px`` the price the book last valued it at, ``notional_usd`` the gross size
    (never negative) and ``weight_pct`` the weight in percent of the book.
    """

    label: str
    coins: tuple[str, ...] = ()
    side: str | None = None
    qty: float | None = None
    notional_usd: float | None = None
    signed_notional_usd: float | None = None
    entry_px: float | None = None
    mark_px: float | None = None
    pnl_usd: float | None = None
    apr_pct: float | None = None
    hours_held: float | None = None
    opened_ms: int | None = None
    weight_pct: float | None = None
    venue: str | None = None


@dataclass(frozen=True, slots=True)
class PositionSchema:
    """The exact keys one writer uses for each snapshot field (``None``: the writer has none)."""

    label: str
    coins: tuple[str, ...] = ()
    side: str | None = None
    qty: str | None = None
    qty_sign: float = 1.0
    notional: str | None = None
    signed_notional: str | None = None
    entry_px: str | None = None
    mark_px: str | None = None
    pnl: str | None = None
    apr: str | None = None
    hours: str | None = None
    opened: str | None = None
    weight_pct: str | None = None
    weight_fraction: str | None = None
    venue: str | None = None


def _text(row: Mapping[str, Any], key: str | None) -> str | None:
    if key is None:
        return None
    value = row.get(key)
    if value is None or value == "":
        return None
    return str(value)


def _num(row: Mapping[str, Any], key: str | None) -> float | None:
    return None if key is None else opt_finite_float(row.get(key))


def is_resting_order(row: Mapping[str, Any]) -> bool:
    """True for a Micro-Alpha ALO order that has not been filled: a quote, not a position."""
    return str(row.get("status") or "") == "resting_alo"


def to_snapshot(schema: PositionSchema, row: Mapping[str, Any]) -> PositionSnapshot | None:
    """Read one writer row through its schema; a row without its label, or an unfilled order, is not a position."""
    label = _text(row, schema.label)
    if label is None or is_resting_order(row):
        return None
    signed = _num(row, schema.signed_notional)
    notional = _num(row, schema.notional)
    if notional is None:
        notional = signed
    side = _text(row, schema.side)
    if side is None and signed is not None and abs(signed) > 0.0:
        side = "long" if signed > 0.0 else "short"
    weight_pct = _num(row, schema.weight_pct)
    if weight_pct is None:
        fraction = _num(row, schema.weight_fraction)
        weight_pct = None if fraction is None else fraction * 100.0
    qty = _num(row, schema.qty)
    opened = _num(row, schema.opened)
    coins = tuple(str(row[k]) for k in schema.coins if row.get(k) is not None and row.get(k) != "")
    return PositionSnapshot(
        label=label,
        coins=coins,
        side=side,
        qty=None if qty is None else qty * schema.qty_sign,
        notional_usd=None if notional is None else abs(notional),
        signed_notional_usd=signed,
        entry_px=_num(row, schema.entry_px),
        mark_px=_num(row, schema.mark_px),
        pnl_usd=_num(row, schema.pnl),
        apr_pct=_num(row, schema.apr),
        hours_held=_num(row, schema.hours),
        opened_ms=int(opened) if opened is not None and opened > 0 else None,
        weight_pct=weight_pct,
        venue=_text(row, schema.venue),
    )


# --------------------------------------------------------------------------- schemas per writer

# Engine-wide schemas: every sleeve of the engine is written by the same code.
_ENGINE_SCHEMAS: dict[str, PositionSchema] = {
    # Autopilot fund and the virtual fund portfolios: one row per sleeve (``autopilot/fund_telemetry``).
    # ``tick_pnl_usd`` is the sleeve's last hour, not the P&L of what it holds: that is in the book's own state.
    "allocator": PositionSchema(label="name", notional="allocation_usd", weight_pct="actual_weight_pct"),
    # Cross-sectional baskets (``apps/xsec``): one signed leg per coin.
    "xsec": PositionSchema(
        label="coin",
        coins=("coin",),
        side="side",
        qty="qty",
        notional="notional_usd",
        signed_notional="signed_notional_usd",
        entry_px="entry_px",
        mark_px="last_mark_px",
        pnl="net_pnl_usd",
        hours="hours_held",
        opened="opened_ms",
    ),
    # Stat-arb pairs: the A leg's notional sizes the pair.
    "pairs": PositionSchema(
        label="pair",
        coins=("coin_a", "coin_b"),
        side="direction",
        notional="notional_a_usd",
        pnl="net_pnl_usd",
        hours="hours_held",
        opened="opened_ms",
    ),
    # Boros fixed-rate locks: a market, not a perp coin.
    "fixed_rate": PositionSchema(
        label="symbol",
        side="side",
        notional="notional_usd",
        pnl="net_pnl_usd",
        apr="live_spread_apr_pct",
        hours="hours_held",
        opened="opened_ms",
        venue="venue",
    ),
    # Micro-alpha bounce legs (``positions``) and settlement legs (``settlement_positions``).
    "event": PositionSchema(
        label="coin",
        coins=("coin",),
        side="side",
        notional="notional_usd",
        entry_px="entry_px",
        mark_px="last_px",
        pnl="net_pnl_usd",
        hours="hours_held",
        opened="opened_ms",
    ),
    # Listing shorts (``ListingPosition``): ``size`` is the shorted base quantity.
    "listing": PositionSchema(
        label="coin",
        coins=("coin",),
        qty="size",
        qty_sign=-1.0,
        notional="notional_usd",
        entry_px="entry_px",
        mark_px="last_mark_px",
        opened="entry_ms",
    ),
    # Crisis-CTA legs as :func:`cta_position_rows` builds them from the fund's ``cta_state``.
    "cta": PositionSchema(
        label="coin",
        coins=("coin",),
        side="side",
        qty="qty",
        notional="notional_usd",
        signed_notional="signed_notional_usd",
        mark_px="mark_px",
        opened="opened_ms",
        weight_fraction="weight",
    ),
    # Metamodel paper tracker (``paper_tracker``): rows keyed by coin, P&L cumulative per coin.
    "metamodel": PositionSchema(
        label="key", coins=("key",), mark_px="last_hl_px", pnl="cum_pnl_usd", venue="cex_venue"
    ),
    # Paper MM queue: one quoting summary per coin (``summaries`` of ``summary.json``).
    "mm": PositionSchema(label="coin", coins=("coin",), pnl="net_pnl_usd"),
    # Testnet risk probe (``hl_testnet_risk``): exchange positions per coin.
    "execution": PositionSchema(
        label="coin", coins=("coin",), qty="szi", notional="notional_usd", entry_px="entry_px", mark_px="mark_px"
    ),
    # Counter-NMR forward-paper hedge (Numerai Spot NMR + Bybit UTA + HL Bear CTA).
    "nmr_hedge": PositionSchema(
        label="coin",
        coins=("coin",),
        side="side",
        qty="qty",
        notional="notional_usd",
        signed_notional="signed_notional_usd",
        mark_px="mark_px",
        venue="venue",
    ),
}

# Per-strategy schemas where the books of one engine are written by different code.
_STRATEGY_SCHEMAS: dict[str, PositionSchema] = {}


def _strategy_schema(strategy_id: str, schema: PositionSchema) -> None:
    _STRATEGY_SCHEMAS[strategy_id] = schema


# Spot long + perp short of one token (``apps/spot_perp``).
_strategy_schema(
    "spot_perp_paper",
    PositionSchema(
        label="base_symbol",
        coins=("base_symbol",),
        side="direction",
        notional="perp_notional_usd",
        pnl="net_pnl_usd",
        apr="live_funding_apr_pct",
        hours="hours_held",
        opened="opened_ms",
    ),
)
# Hyperliquid perp against another DEX's perp (``hl_cross_dex_paper``).
_strategy_schema(
    "cross_dex_paper",
    PositionSchema(
        label="coin",
        coins=("coin",),
        side="direction",
        notional="leg_notional_usd",
        mark_px="last_hl_px",
        pnl="net_pnl_usd",
        apr="live_spread_apr_pct",
        hours="hours_held",
        opened="opened_ms",
    ),
)
# Hyperliquid perp against a CEX perp (``apps/cex_dex``).
_strategy_schema(
    "cex_dex_paper",
    PositionSchema(
        label="coin",
        coins=("coin",),
        side="direction",
        notional="leg_notional_usd",
        mark_px="last_hl_px",
        pnl="net_pnl_usd",
        apr="live_spread_apr_pct",
        hours="hours_held",
        opened="opened_ms",
        venue="cex_venue",
    ),
)
# HIP-3 builder-dex perp pair of one underlying (``hl_hip3_paper``).
_strategy_schema(
    "hip3_paper",
    PositionSchema(
        label="base_symbol",
        coins=("short_symbol", "long_symbol"),
        side="direction",
        notional="leg_notional_usd",
        pnl="net_pnl_usd",
        apr="live_spread_apr_pct",
        hours="hours_held",
        opened="opened_ms",
    ),
)


def _resolve(key: str) -> tuple[str | None, PositionSchema | None]:
    """``(engine, schema)`` for a strategy id, analytics id, alias or engine name."""
    spec = STRATEGY_REGISTRY.by_analytics_id(key) or STRATEGY_REGISTRY.resolve(key)
    if spec is not None:
        schema = _STRATEGY_SCHEMAS.get(spec.id) or _ENGINE_SCHEMAS.get(str(spec.engine))
        return spec.engine, schema
    return (key, _ENGINE_SCHEMAS[key]) if key in _ENGINE_SCHEMAS else (None, None)


def has_position_schema(engine_or_strategy_id: str) -> bool:
    """True when the book (or engine) has a position schema."""
    return _resolve(engine_or_strategy_id)[1] is not None


def position_schema(engine_or_strategy_id: str) -> PositionSchema:
    """The schema of a book; ``ValueError`` for a book without one (never another book's keys)."""
    schema = _resolve(engine_or_strategy_id)[1]
    if schema is None:
        raise ValueError(f"no position schema for {engine_or_strategy_id!r}")
    return schema


# --------------------------------------------------------------------------- rows of a source document


def _f(value: object, default: float = 0.0) -> float:
    # Same coercion as the CTA ledger reader this replaces (``float()`` of any scalar, finite only).
    try:
        x = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def cta_position_rows(fund_state: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Crisis-CTA legs held inside one fund's ``state.json`` (its ``cta_state`` ledger)."""
    st = _mapping(fund_state)
    cta_st = _mapping(st.get("cta_state"))
    cta_alloc = max(0.0, _f(_mapping(st.get("sleeve_allocations_usd")).get("crisis_cta")))
    pos_qty = _mapping(cta_st.get("positions_qty"))
    weights = _mapping(cta_st.get("weights"))
    assets = _mapping(cta_st.get("assets"))
    last_closes = _mapping(cta_st.get("last_closes"))
    leg_opened = _mapping(cta_st.get("leg_opened_ms"))
    positions: list[dict[str, Any]] = []
    for coin in sorted(set(pos_qty.keys()) | set(weights.keys()) | set(assets.keys())):
        qty = _f(pos_qty.get(coin), 0.0)
        a_info = _mapping(assets.get(coin))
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
    return positions


def _keyed_rows(value: object, suffix: str = "") -> list[dict[str, Any]]:
    if not isinstance(value, Mapping):
        return []
    return [dict(v, key=f"{k}{suffix}") for k, v in value.items() if isinstance(v, Mapping)]


def _rows_allocator(doc: Mapping[str, Any]) -> list[Any]:
    return list(doc.get("sleeves") or [])


def _rows_execution(doc: Mapping[str, Any]) -> list[Any]:
    per_coin = doc.get("per_coin")
    if isinstance(per_coin, list):
        return [dict(v) for v in per_coin if isinstance(v, Mapping)]
    return _keyed_rows(per_coin)


def _rows_event(doc: Mapping[str, Any]) -> list[Any]:
    return _keyed_rows(doc.get("positions")) + _keyed_rows(doc.get("settlement_positions"), ":settlement_00")


def _rows_nmr_hedge(doc: Mapping[str, Any]) -> list[Any]:
    rows: list[dict[str, Any]] = []
    dec = _mapping(doc.get("last_decision"))
    nmr_tokens = _f(doc.get("nmr_total_tokens"))
    nmr_eq = _f(doc.get("nmr_eq_usd"))
    nmr_px = _f(dec.get("nmr_mark_price"), (nmr_eq / nmr_tokens) if nmr_tokens > 0.0 else 0.0)
    if nmr_tokens > 0.0 or nmr_eq > 0.0:
        rows.append(
            {
                "key": "NMR:numerai",
                "coin": "NMR",
                "side": "long",
                "direction": "Spot Long · Numerai",
                "qty": round(nmr_tokens, 4),
                "mark_px": round(nmr_px, 4) if nmr_px > 0.0 else None,
                "notional_usd": round(abs(nmr_eq), 2),
                "signed_notional_usd": round(abs(nmr_eq), 2),
                "venue": "Numerai",
            }
        )

    bb = _mapping(doc.get("bybit"))
    bb_pos = _mapping(bb.get("positions_qty"))
    proxy_qty = _mapping(dec.get("nmr_proxy_targets_short_qty"))
    proxy_ntl = _mapping(dec.get("nmr_proxy_targets_notional_usd"))
    bear_qty = _mapping(dec.get("bear_targets_short_qty"))
    bear_ntl = _mapping(dec.get("bear_targets_notional_usd"))
    for coin in sorted(bb_pos.keys()):
        qty = _f(bb_pos.get(coin))
        if abs(qty) <= 1e-12:
            continue
        c_str = str(coin)
        side = "long" if qty > 0.0 else "short"
        if c_str == "NMR":
            mark = nmr_px if nmr_px > 0.0 else None
            ntl = (abs(qty) * nmr_px) if nmr_px > 0.0 else None
        else:
            t_qty = abs(_f(proxy_qty.get(c_str)))
            t_ntl = abs(_f(proxy_ntl.get(c_str)))
            if t_qty <= 1e-12 or t_ntl <= 0.0:
                t_qty = abs(_f(bear_qty.get(c_str)))
                t_ntl = abs(_f(bear_ntl.get(c_str)))
            mark = (t_ntl / t_qty) if (t_qty > 1e-12 and t_ntl > 0.0) else None
            ntl = (abs(qty) * mark) if mark is not None else None
        signed = (ntl if qty > 0.0 else -ntl) if ntl is not None else None
        rows.append(
            {
                "key": f"{c_str}:bybit",
                "coin": c_str,
                "side": side,
                "direction": f"{'Long' if qty > 0.0 else 'Short'} · Bybit UTA",
                "qty": round(qty, 6),
                "mark_px": round(mark, 4) if mark is not None else None,
                "notional_usd": round(ntl, 2) if ntl is not None else None,
                "signed_notional_usd": round(signed, 2) if signed is not None else None,
                "venue": "Bybit UTA",
            }
        )

    hl = _mapping(doc.get("hyperliquid"))
    hl_pos = _mapping(hl.get("positions_qty"))
    for coin in sorted(hl_pos.keys()):
        qty = _f(hl_pos.get(coin))
        if abs(qty) <= 1e-12:
            continue
        c_str = str(coin)
        side = "long" if qty > 0.0 else "short"
        t_qty = abs(_f(bear_qty.get(c_str)))
        t_ntl = abs(_f(bear_ntl.get(c_str)))
        mark = (t_ntl / t_qty) if (t_qty > 1e-12 and t_ntl > 0.0) else None
        ntl = (abs(qty) * mark) if mark is not None else None
        signed = (ntl if qty > 0.0 else -ntl) if ntl is not None else None
        rows.append(
            {
                "key": f"{c_str}:hyperliquid",
                "coin": c_str,
                "side": side,
                "direction": f"{'Long' if qty > 0.0 else 'Short'} · Hyperliquid",
                "qty": round(qty, 6),
                "mark_px": round(mark, 4) if mark is not None else None,
                "notional_usd": round(ntl, 2) if ntl is not None else None,
                "signed_notional_usd": round(signed, 2) if signed is not None else None,
                "venue": "Hyperliquid",
            }
        )
    return rows


# Where each engine's writer keeps its rows; every other engine writes a ``positions`` map.
_ROW_SOURCES: dict[str, Callable[[Mapping[str, Any]], list[Any]]] = {
    "allocator": _rows_allocator,
    "cta": cta_position_rows,
    "mm": lambda doc: (
        list(doc["positions"])
        if isinstance(doc.get("positions"), list)
        else _keyed_rows(doc.get("summaries") or doc.get("positions"))
    ),
    "execution": _rows_execution,
    "event": _rows_event,
    "nmr_hedge": _rows_nmr_hedge,
}


def position_rows(engine_or_strategy_id: str, source: Mapping[str, Any] | None) -> list[Any]:
    """Raw position rows of a book's source document, as its writer stored them.

    The source is the book's ``state.json``; for the Crisis-CTA sleeve the fund's ``state.json``,
    for the MM queue its ``summary.json`` and for the Testnet book the risk probe's ``latest.json``.
    """
    if not isinstance(source, Mapping):
        return []
    engine = _resolve(engine_or_strategy_id)[0]
    reader = _ROW_SOURCES.get(str(engine))
    return reader(source) if reader is not None else _keyed_rows(source.get("positions"))


def snapshot_rows(engine_or_strategy_id: str, rows: Iterable[Any]) -> list[PositionSnapshot]:
    """Snapshots of raw rows already read for a book (non-dict and unlabeled rows and resting orders are skipped)."""
    schema = position_schema(engine_or_strategy_id)
    out: list[PositionSnapshot] = []
    for row in rows:
        if isinstance(row, Mapping):
            snap = to_snapshot(schema, row)
            if snap is not None:
                out.append(snap)
    return out


def read_positions(engine_or_strategy_id: str, source: Mapping[str, Any] | None) -> list[PositionSnapshot]:
    """Open positions of one book's source document in the shared schema."""
    return snapshot_rows(engine_or_strategy_id, position_rows(engine_or_strategy_id, source))
