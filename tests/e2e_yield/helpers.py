"""Opaque-box E2E test helpers, deterministic synthetic factories, and security assertions.

All helpers interact strictly through public module APIs, public Typer CLI runners,
and persisted public JSON/Parquet state schemas — zero private ``_`` internals are
mocked or patched. Compatible with baseline ``7d3b68a`` and planned P0/P1/P2 contracts.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import fields as dataclass_fields, is_dataclass
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import httpx
import numpy as np
import pandas as pd
from typer.models import ParameterInfo
from typer.testing import CliRunner, Result

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_autopilot as ap
from hl_quant import hl_boros_fixed_funding as boros_ff
from hl_quant import hl_circuit_breaker as cb
from hl_quant import hl_hip3_builder_arb as hip3_arb
from hl_quant import hl_hyperevm_defi as evm
from hl_quant import hl_mm_avellaneda_stoikov as mm_as
from hl_quant import hl_testnet_executor as te
from hl_quant import scheduler as sched
from hl_quant.cross_usdc_micro_execution import MicroExecutionError, require_mainnet_execution_opt_in

REPO_WORKTREE_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_ANALYTICS_DIR = REPO_WORKTREE_ROOT / "scripts" / "analytics"
HOURS_PER_YEAR = cds.HOURS_PER_YEAR

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences emitted by Rich/Typer in CI terminals."""
    return _ANSI_ESCAPE_RE.sub("", text)

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key_hex_0x", re.compile(r"\b0x[0-9a-fA-F]{64}\b")),
    ("telegram_bot_token", re.compile(r"\b\d{8,12}:[A-Za-z0-9_-]{30,}\b")),
    ("raw_private_key_assignment", re.compile(r"(?i)HL_TESTNET_PRIVATE_KEY\s*=\s*['\"]?[0-9a-fA-Fx]{16,}")),
    ("bearer_token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._-]{20,}")),
    ("raw_secret_assignment", re.compile(r"(?i)\b(?:API_KEY|API_SECRET|PRIVATE_KEY)\s*=\s*['\"]?[A-Za-z0-9_-]{16,}")),
    ("rpc_url_api_key", re.compile(r"(?i)(?:/v[23]/|api[-_]?key=|token=)[A-Za-z0-9_-]{16,}")),
)


# --------------------------------------------------------------------------- Config & State Inspection Helpers


def has_config_fields(cls: type[Any], *field_names: str) -> bool:
    """Return True if dataclass/callable ``cls`` exposes every named init field/parameter."""
    if is_dataclass(cls):
        known = {f.name for f in dataclass_fields(cls) if f.init}
    else:
        known = set(inspect.signature(cls).parameters.keys())
    return all(name in known for name in field_names)


def build_config_if_supported(cls: type[Any], **kwargs: Any) -> Any:
    """Instantiate ``cls`` using only init fields/parameters present on the current codebase."""
    if is_dataclass(cls):
        known = {f.name for f in dataclass_fields(cls) if f.init}
    else:
        known = set(inspect.signature(cls).parameters.keys())
    supported = {k: v for k, v in kwargs.items() if k in known}
    return cls(**supported)


def read_state_json(path: Path) -> dict[str, Any]:
    """Read and parse a persisted JSON state/snapshot file as a dict."""
    if not path.is_file():
        raise FileNotFoundError(f"State JSON not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def write_state_json(path: Path, payload: dict[str, Any]) -> Path:
    """Atomically write a JSON dict to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)
    return path


# --------------------------------------------------------------------------- Typer CLI Invocation Helper


def load_script_module(script_stem: str) -> Any:
    """Load ``scripts/analytics/<script_stem>.py`` as an isolated module object."""
    stem = script_stem[:-3] if script_stem.endswith(".py") else script_stem
    script_path = SCRIPTS_ANALYTICS_DIR / f"{stem}.py"
    if not script_path.is_file():
        raise FileNotFoundError(f"Analytics script not found: {script_path}")
    mod_name = f"_e2e_cli_{stem}"
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load script spec for {script_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    return mod


def _rebase_path_under_root(val: Any, orig_root: Path, new_root: Path) -> Path | None:
    if not isinstance(val, Path):
        return None
    if val.is_relative_to(orig_root):
        return new_root / val.relative_to(orig_root)
    resolved_orig = orig_root.resolve()
    resolved_val = val.resolve()
    if resolved_val.is_relative_to(resolved_orig):
        return new_root / resolved_val.relative_to(resolved_orig)
    return None


def _rebind_typer_root_defaults(app: Any, orig_root: Path, new_root: Path) -> list[tuple[Any, str, Any]]:
    """Temporarily rebind import-time Typer ``OptionInfo``/``Path`` defaults pointing under ``orig_root``."""
    restorations: list[tuple[Any, str, Any]] = []
    callbacks: list[Any] = [
        cmd.callback for cmd in getattr(app, "registered_commands", ()) if getattr(cmd, "callback", None) is not None
    ]
    reg_cb = getattr(app, "registered_callback", None)
    if reg_cb is not None and getattr(reg_cb, "callback", None) is not None:
        callbacks.append(reg_cb.callback)

    for cb in callbacks:
        if cb.__defaults__:
            orig_defaults = cb.__defaults__
            new_defaults: list[Any] = list(orig_defaults)
            tuple_changed = False
            for idx, item in enumerate(orig_defaults):
                if isinstance(item, ParameterInfo):
                    rebased = _rebase_path_under_root(item.default, orig_root, new_root)
                    if rebased is not None:
                        restorations.append((item, "default", item.default))
                        item.default = rebased
                else:
                    rebased = _rebase_path_under_root(item, orig_root, new_root)
                    if rebased is not None:
                        new_defaults[idx] = rebased
                        tuple_changed = True
            if tuple_changed:
                restorations.append((cb, "__defaults__", orig_defaults))
                cb.__defaults__ = tuple(new_defaults)

        if cb.__kwdefaults__:
            orig_kw = cb.__kwdefaults__
            for key, item in list(orig_kw.items()):
                if isinstance(item, ParameterInfo):
                    rebased = _rebase_path_under_root(item.default, orig_root, new_root)
                    if rebased is not None:
                        restorations.append((item, "default", item.default))
                        item.default = rebased
                else:
                    rebased = _rebase_path_under_root(item, orig_root, new_root)
                    if rebased is not None:
                        restorations.append((orig_kw, f"kw:{key}", item))
                        orig_kw[key] = rebased

        for param in inspect.signature(cb).parameters.values():
            for meta in getattr(param.annotation, "__metadata__", ()):
                if isinstance(meta, ParameterInfo):
                    rebased = _rebase_path_under_root(meta.default, orig_root, new_root)
                    if rebased is not None:
                        restorations.append((meta, "default", meta.default))
                        meta.default = rebased

    return restorations


def invoke_script_app(
    script_stem: str,
    args: Sequence[str],
    *,
    monkeypatch: Any = None,
    root_dir: Path | None = None,
) -> Result:
    """Invoke a Typer ``app`` in ``scripts/analytics/<script_stem>.py`` via CliRunner.

    When ``root_dir`` is provided and the module exposes ``ROOT``, temporarily redirects
    ``mod.ROOT`` AND any import-time Typer ``OptionInfo``/``Path`` defaults pointing under
    the original ``ROOT`` so scripts stay isolated from repo ``data/`` even when optional
    path flags are omitted.
    """
    _ = monkeypatch
    mod = load_script_module(script_stem)
    app = getattr(mod, "app", None)
    if app is None:
        raise AttributeError(f"Script {script_stem} does not expose a Typer `app`")
    runner = CliRunner()
    invoke_env = {"COLUMNS": "200", "NO_COLOR": "1"} if "--help" in args else None
    if root_dir is not None and hasattr(mod, "ROOT"):
        old_root = Path(mod.ROOT)
        new_root = Path(root_dir)
        restorations = _rebind_typer_root_defaults(app, old_root, new_root)
        mod.ROOT = new_root
        try:
            return runner.invoke(app, list(args), env=invoke_env)
        finally:
            mod.ROOT = old_root
            for target, kind, old_val in reversed(restorations):
                if kind.startswith("kw:"):
                    target[kind[3:]] = old_val
                else:
                    setattr(target, kind, old_val)
    return runner.invoke(app, list(args), env=invoke_env)


# --------------------------------------------------------------------------- L2 Book & Market-Making Factories


def make_l2_book(
    mid_px: float,
    *,
    spread_bps: float = 4.0,
    depth_per_level_usd: float = 25_000.0,
    levels: int = 5,
    step_bps: float = 2.0,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Build deterministic ``(bids, asks)`` L2 depth levels around ``mid_px``."""
    half_sp = (spread_bps / 2.0) / 1e4
    step = step_bps / 1e4
    bids: list[tuple[float, float]] = []
    asks: list[tuple[float, float]] = []
    for i in range(max(1, levels)):
        b_px = round(mid_px * (1.0 - half_sp - i * step), 8)
        a_px = round(mid_px * (1.0 + half_sp + i * step), 8)
        bids.append((b_px, round(depth_per_level_usd / max(b_px, 1e-9), 6)))
        asks.append((a_px, round(depth_per_level_usd / max(a_px, 1e-9), 6)))
    return bids, asks


def make_book_fetcher(
    books_by_key: dict[Any, tuple[list[tuple[float, float]], list[tuple[float, float]]]] | None = None,
    *,
    default_mid: float = 100.0,
    default_spread_bps: float = 4.0,
    depth_per_level_usd: float = 25_000.0,
):
    """Build a callable compatible with ``hip3``, ``spot_perp``, ``cross_dex``, and ``cex_dex`` book_fetcher hooks."""
    mapping: dict[Any, tuple[list[tuple[float, float]], list[tuple[float, float]]]] = {
        k: (list(v[0]), list(v[1])) for k, v in (books_by_key or {}).items()
    }
    default_book = make_l2_book(
        default_mid,
        spread_bps=default_spread_bps,
        depth_per_level_usd=depth_per_level_usd,
    )

    def _copy_book(
        book: tuple[list[tuple[float, float]], list[tuple[float, float]]],
    ) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        return list(book[0]), list(book[1])

    def _fetch(*args: Any, **_kwargs: Any) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        if len(args) == 1:
            sym = str(args[0])
            return _copy_book(mapping.get(sym, default_book))
        if len(args) == 2:
            venue_or_dex, sym = str(args[0]), str(args[1])
            if (venue_or_dex, sym) in mapping:
                return _copy_book(mapping[(venue_or_dex, sym)])
            return _copy_book(mapping.get(sym, default_book))
        if len(args) >= 3:
            venue, raw_sym, coin = str(args[0]), str(args[1]), str(args[2])
            for key in ((venue, raw_sym), (venue, coin), raw_sym, coin):
                if key in mapping:
                    return _copy_book(mapping[key])
            return _copy_book(default_book)
        return _copy_book(default_book)

    return _fetch


def make_as_l2_snapshot(
    coin: str = "ETH",
    *,
    mid_px: float = 2500.0,
    spread_bps: float = 8.0,
    bid_sz1: float = 5.0,
    ask_sz1: float = 5.0,
    imbalance5: float = 0.0,
    observed_ms: int = 1_700_000_000_000,
) -> mm_as.L2BookSnapshot:
    """Build a deterministic ``L2BookSnapshot`` for A-S MM quoting."""
    half = mid_px * (spread_bps / 2.0) / 1e4
    best_bid = round(mid_px - half, 6)
    best_ask = round(mid_px + half, 6)
    tot1 = bid_sz1 + ask_sz1
    microprice = (best_bid * ask_sz1 + best_ask * bid_sz1) / tot1 if tot1 > 0 else mid_px
    return mm_as.L2BookSnapshot(
        coin=coin,
        observed_ms=observed_ms,
        best_bid=best_bid,
        best_ask=best_ask,
        bid_sz1=bid_sz1,
        ask_sz1=ask_sz1,
        imbalance5=imbalance5,
        mid_px=mid_px,
        microprice=microprice,
        book_spread_bps=spread_bps,
    )


def make_asset_spec(
    coin: str = "ETH",
    *,
    sz_decimals: int = 4,
    max_leverage: int = 25,
    only_isolated: bool = False,
    margin_mode: str = "normal",
    growth_mode: bool = False,
) -> te.AssetSpec:
    """Build an ``AssetSpec`` for A-S MM and Testnet executor tests."""
    return te.AssetSpec(
        coin=coin,
        sz_decimals=sz_decimals,
        max_leverage=max_leverage,
        only_isolated=only_isolated,
        margin_mode=margin_mode,
        growth_mode=growth_mode,
    )


# --------------------------------------------------------------------------- Cross-DEX, CEX-DEX, Boros, HIP-3, Spot+Perp


def make_dex_quote(
    dex: str,
    coin: str,
    *,
    raw_symbol: str | None = None,
    mark_px: float = 100.0,
    funding_apr_pct: float = 30.0,
    day_vol_usd: float = 10_000_000.0,
    oi_usd: float = 20_000_000.0,
    spread_bps: float | None = 2.0,
    oracle_px: float | None = None,
    funding_interval_h: float = 1.0,
    next_funding_ms: int | None = None,
    vol_missing: bool = False,
) -> cds.DexMarketQuote:
    """Build a deterministic ``DexMarketQuote`` with exact annualized/hourly funding consistency."""
    rate_h = funding_apr_pct / 100.0 / HOURS_PER_YEAR
    return cds.DexMarketQuote(
        dex=dex,
        coin=coin,
        raw_symbol=raw_symbol or coin,
        mark_px=mark_px,
        funding_rate_h=rate_h,
        funding_apr_pct=funding_apr_pct,
        day_vol_usd=day_vol_usd,
        oi_usd=oi_usd,
        spread_bps=spread_bps,
        oracle_px=oracle_px if oracle_px is not None else mark_px,
        funding_interval_h=funding_interval_h,
        next_funding_ms=next_funding_ms,
        vol_missing=vol_missing,
    )


def make_boros_market(
    market_id: int = 1,
    *,
    name: str = "Hyperliquid ETH 28d",
    symbol: str = "HL-ETH-28D",
    underlying: str = "ETH",
    days_to_maturity: float = 28.0,
    mark_apr_pct: float = 18.0,
    mid_apr_pct: float = 18.0,
    best_bid_apr_pct: float | None = 18.5,
    best_ask_apr_pct: float | None = 19.0,
    floating_apr_pct: float = 8.0,
    notional_oi: float = 500_000.0,
    volume_24h: float = 150_000.0,
    maturity_ts: int = 1_702_419_200,
    is_spread_market: bool = False,
    is_hyperliquid: bool = True,
    collateral_symbol: str = "USDT0",
    is_actionable: bool = True,
) -> boros_ff.BorosActiveMarket:
    """Build a deterministic ``BorosActiveMarket`` with computed spread and TTM hurdle fields."""
    bid_ask_apr = (
        round(best_ask_apr_pct - best_bid_apr_pct, 3)
        if best_bid_apr_pct is not None and best_ask_apr_pct is not None
        else None
    )
    mat_spread_bps = (
        round(bid_ask_apr * (days_to_maturity / 365.0) * 100.0, 2)
        if bid_ask_apr is not None
        else None
    )
    fixed_minus_float = round(best_bid_apr_pct - floating_apr_pct, 3) if best_bid_apr_pct is not None else None
    float_minus_fixed = round(floating_apr_pct - best_ask_apr_pct, 3) if best_ask_apr_pct is not None else None
    hurdle = boros_ff.compute_boros_ttm_lock_hurdle_apr(days_to_maturity)
    if fixed_minus_float is not None and fixed_minus_float >= hurdle:
        action = "SHORT_YU"
    elif float_minus_fixed is not None and float_minus_fixed >= hurdle:
        action = "LONG_YU"
    else:
        action = "HOLD"
    return boros_ff.BorosActiveMarket(
        market_id=market_id,
        name=name,
        symbol=symbol,
        underlying=underlying,
        is_spread_market=is_spread_market,
        is_hyperliquid=is_hyperliquid,
        maturity_ts=maturity_ts,
        days_to_maturity=days_to_maturity,
        mark_apr_pct=mark_apr_pct,
        mid_apr_pct=mid_apr_pct,
        best_bid_apr_pct=best_bid_apr_pct,
        best_ask_apr_pct=best_ask_apr_pct,
        floating_apr_pct=floating_apr_pct,
        boros_bid_ask_apr_pct=bid_ask_apr,
        maturity_spread_cost_bps=mat_spread_bps,
        fixed_minus_float_bid_pct=fixed_minus_float,
        float_minus_fixed_ask_pct=float_minus_fixed,
        notional_oi=notional_oi,
        volume_24h=volume_24h,
        recommended_action=action,
        is_actionable=is_actionable,
        collateral_symbol=collateral_symbol,
        dynamic_lock_hurdle_apr_pct=hurdle,
    )


def make_boros_snapshot(
    markets: list[boros_ff.BorosActiveMarket] | None = None,
    *,
    observed_at_ms: int = 1_700_000_000_000,
) -> boros_ff.BorosScannerSnapshot:
    """Build a deterministic ``BorosScannerSnapshot``."""
    mkts = list(markets) if markets is not None else [make_boros_market()]
    return boros_ff.BorosScannerSnapshot(
        observed_at_ms=observed_at_ms,
        total_markets_scanned=len(mkts),
        active_markets_count=len(mkts),
        hl_and_spread_count=sum(1 for m in mkts if m.is_hyperliquid or m.is_spread_market),
        markets=mkts,
    )


def make_hip3_market_pair(
    base_symbol: str = "NVDA",
    *,
    short_dex: str = "xyz",
    long_dex: str = "io",
    mark_px: float = 120.0,
    oracle_px: float = 120.0,
    oracle_div_bps: float = 1.0,
    short_apr_pct: float = 45.0,
    long_apr_pct: float = 5.0,
    day_vol_usd: float = 2_500_000.0,
    oi_usd: float = 5_000_000.0,
    only_isolated: bool = True,
    max_leverage: int = 10,
    growth_mode: bool = False,
) -> tuple[hip3_arb.Hip3BuilderMarket, hip3_arb.Hip3BuilderMarket]:
    """Create a matched ``(short_mkt, long_mkt)`` HIP-3 builder pair with controllable oracle divergence."""
    short_ora = oracle_px * (1.0 + oracle_div_bps / 1e4)
    long_ora = oracle_px
    short_basis = (mark_px - short_ora) / short_ora * 1e4 if short_ora > 0 else 0.0
    long_basis = (mark_px - long_ora) / long_ora * 1e4 if long_ora > 0 else 0.0
    maker_bps = 0.30 if growth_mode else 1.5
    taker_bps = 0.45 if growth_mode else 4.5
    short_mkt = hip3_arb.Hip3BuilderMarket(
        dex=short_dex,
        dex_full_name=f"{short_dex} Builder",
        full_symbol=f"{short_dex}:{base_symbol}",
        base_symbol=base_symbol,
        mark_px=mark_px,
        oracle_px=short_ora,
        basis_vs_oracle_bps=round(short_basis, 2),
        funding_rate_h=short_apr_pct / 100.0 / HOURS_PER_YEAR,
        funding_apr_pct=short_apr_pct,
        day_vol_usd=day_vol_usd,
        oi_usd=oi_usd,
        only_isolated=only_isolated,
        max_leverage=max_leverage,
        growth_mode=growth_mode,
        est_taker_fee_bps=taker_bps,
        est_maker_fee_bps=maker_bps,
    )
    long_mkt = hip3_arb.Hip3BuilderMarket(
        dex=long_dex,
        dex_full_name=f"{long_dex} Builder",
        full_symbol=f"{long_dex}:{base_symbol}",
        base_symbol=base_symbol,
        mark_px=mark_px,
        oracle_px=long_ora,
        basis_vs_oracle_bps=round(long_basis, 2),
        funding_rate_h=long_apr_pct / 100.0 / HOURS_PER_YEAR,
        funding_apr_pct=long_apr_pct,
        day_vol_usd=day_vol_usd,
        oi_usd=oi_usd,
        only_isolated=only_isolated,
        max_leverage=max_leverage,
        growth_mode=growth_mode,
        est_taker_fee_bps=taker_bps,
        est_maker_fee_bps=maker_bps,
    )
    return short_mkt, long_mkt


def make_spot_perp_market(
    base_symbol: str = "ETH",
    *,
    spot_pair: str | None = None,
    spot_token: str | None = None,
    spot_mid_px: float = 2500.0,
    perp_mark_px: float = 2501.0,
    perp_oracle_px: float = 2500.0,
    funding_apr_pct: float = 30.0,
    spot_day_vol_usd: float = 5_000_000.0,
    perp_day_vol_usd: float = 50_000_000.0,
    perp_oi_usd: float = 30_000_000.0,
    only_isolated: bool = False,
    max_leverage: int = 25,
    is_proxy_hedge: bool = False,
    quote_token: str = "USDC",
) -> dict[str, Any]:
    """Build a synthetic matched market dict matching ``fetch_matched_spot_perp_markets`` schema."""
    default_tokens = {"BTC": ("UBTC", "@142"), "ETH": ("UETH", "@151"), "SOL": ("USOL", "@156"), "HYPE": ("HYPE", "@107")}
    tok, pair = default_tokens.get(base_symbol.upper(), (f"U{base_symbol.upper()}", f"@{base_symbol.upper()}"))
    return {
        "base_symbol": base_symbol,
        "spot_pair": spot_pair or pair,
        "spot_token": spot_token or tok,
        "quote_token": quote_token,
        "is_proxy_hedge": is_proxy_hedge,
        "spot_mid_px": spot_mid_px,
        "spot_day_vol_usd": spot_day_vol_usd,
        "perp_mark_px": perp_mark_px,
        "perp_oracle_px": perp_oracle_px,
        "funding_rate_h": funding_apr_pct / 100.0 / HOURS_PER_YEAR,
        "perp_day_vol_usd": perp_day_vol_usd,
        "perp_oi_usd": perp_oi_usd,
        "only_isolated": only_isolated,
        "max_leverage": max_leverage,
    }


def make_spot_perp_markets(specs: Sequence[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Build a list of matched Spot+Perp market dicts (defaults to ETH, SOL, BTC)."""
    if specs is not None:
        return [make_spot_perp_market(**spec) for spec in specs]
    return [
        make_spot_perp_market("ETH", spot_mid_px=2500.0, perp_mark_px=2501.0, perp_oracle_px=2500.0, funding_apr_pct=32.0),
        make_spot_perp_market("SOL", spot_mid_px=150.0, perp_mark_px=150.05, perp_oracle_px=150.0, funding_apr_pct=28.0),
        make_spot_perp_market("BTC", spot_mid_px=80_000.0, perp_mark_px=80_020.0, perp_oracle_px=80_000.0, funding_apr_pct=24.0),
    ]


# --------------------------------------------------------------------------- Stat-Arb & Autopilot Factories


def make_cointegrated_candles(
    *,
    n_bars: int = 90,
    base_a: float = 2500.0,
    base_b: float = 50_000.0,
    beta: float = 1.0,
    shock_z: float = 2.4,
    phi: float = 0.80,
    seed: int = 42,
) -> tuple[list[float], list[float]]:
    """Generate deterministic cointegrated candle closes with stationary OU spread and terminal z-shock."""
    rng = np.random.default_rng(seed)
    b_rets = rng.normal(0.0, 0.004, size=n_bars)
    log_b = math.log(base_b) + np.cumsum(b_rets)
    spread = np.zeros(n_bars, dtype=float)
    eps_std = 0.004
    for i in range(1, n_bars - 1):
        spread[i] = phi * spread[i - 1] + rng.normal(0.0, eps_std)
    hist_sd = float(np.std(spread[:-1], ddof=1)) or eps_std
    spread[-1] = float(np.mean(spread[:-1])) + shock_z * hist_sd
    log_a = math.log(base_a) + beta * (log_b - math.log(base_b)) + spread
    return [round(float(math.exp(x)), 6) for x in log_a], [round(float(math.exp(x)), 6) for x in log_b]


def make_divergent_candles(
    *,
    n_bars: int = 90,
    base_a: float = 2500.0,
    base_b: float = 50_000.0,
    drift_per_bar: float = 0.005,
    seed: int = 42,
) -> tuple[list[float], list[float]]:
    """Generate deterministic non-stationary, persistent/trending candle closes (cointegration break)."""
    rng = np.random.default_rng(seed)
    b_rets = rng.normal(0.0, 0.003, size=n_bars)
    log_b = math.log(base_b) + np.cumsum(b_rets)
    t = np.arange(n_bars, dtype=float)
    increments = np.zeros(n_bars, dtype=float)
    eps = rng.normal(0.0, 0.0015, size=n_bars)
    for i in range(1, n_bars):
        increments[i] = 0.85 * increments[i - 1] + eps[i]
    drift = drift_per_bar * (0.4 * t + 1.2 * (t**2) / max(n_bars, 1))
    spread = drift + np.cumsum(increments)
    log_a = math.log(base_a) + (log_b - math.log(base_b)) + spread
    return [round(float(math.exp(x)), 6) for x in log_a], [round(float(math.exp(x)), 6) for x in log_b]


def make_daily_closes(
    coins: Sequence[str] | None = None,
    *,
    n_days: int = 65,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Generate deterministic daily close series for ``CTA_UNIVERSE`` (or custom coins)."""
    target_coins = list(coins) if coins is not None else list(ap.CTA_UNIVERSE)
    rng = np.random.default_rng(seed)
    base_prices = {"BTC": 80_000.0, "ETH": 2_500.0, "SOL": 150.0, "HYPE": 20.0, "PAXG": 2_600.0}
    out: dict[str, list[float]] = {}
    for idx, coin in enumerate(target_coins):
        px0 = base_prices.get(coin.upper(), 100.0 + idx * 10.0)
        rets = rng.normal(0.0005, 0.015, size=n_days)
        series = px0 * np.exp(np.cumsum(rets))
        out[coin] = [round(float(x), 4) for x in series]
    return out


def seed_sleeve_state(
    data_root: Path,
    sleeve_name: str,
    *,
    equity_usd: float = 50_000.0,
    starting_capital_usd: float = 50_000.0,
    positions: dict[str, Any] | None = None,
    free_cash_usd: float | None = None,
    hlp_reserve_usd: float | None = None,
    blended_portfolio_apr_pct: float = 15.0,
    tick_returns: Sequence[float] | None = None,
    base_ts_ms: int = 1_700_000_000_000,
    tick_dt_hours: float = 4.0,
    **extra_state: Any,
) -> Path:
    """Seed a sleeve's ``state.json`` (or ``summary.json`` for ``mm_as_sleeve``) and optional ``ticks.parquet``."""
    dir_map = {
        "spot_perp_paper": "hl_spot_perp_paper",
        "cross_dex_paper": "hl_cross_dex_paper",
        "cex_dex_paper": "hl_cex_dex_paper",
        "stat_arb_paper": "hl_stat_arb_paper",
        "hip3_paper": "hl_hip3_paper",
        "boros_paper": "hl_boros_paper",
        "micro_alpha_paper": "hl_micro_alpha_paper",
        "metamodel_paper": "hl_metamodel",
        "mm_as_sleeve": "hl_mm_testnet",
    }
    sub = dir_map.get(sleeve_name, f"hl_{sleeve_name}")
    sleeve_dir = data_root / sub
    sleeve_dir.mkdir(parents=True, exist_ok=True)
    pos = dict(positions or {})

    if sleeve_name == "mm_as_sleeve":
        doc: dict[str, Any] = {
            "starting_capital_usd": starting_capital_usd,
            "equity_usd": equity_usd,
            "observed_at_ms": base_ts_ms,
            "summaries": extra_state.pop(
                "summaries",
                {
                    "ETH": {
                        "fills_count": 15,
                        "vw_markout_5s_bps": 1.2,
                        "net_pnl_usd": equity_usd - starting_capital_usd,
                    }
                },
            ),
            **extra_state,
        }
        state_path = write_state_json(sleeve_dir / "summary.json", doc)
    else:
        eff_free = float(free_cash_usd) if free_cash_usd is not None else (equity_usd if not pos else equity_usd * 0.25)
        payload: dict[str, Any] = {
            "starting_capital_usd": starting_capital_usd,
            "equity_usd": equity_usd,
            "free_cash_usd": eff_free,
            "positions": pos,
            "last_tick_ms": base_ts_ms,
            "risk_telemetry": {"gross_leverage": 1.2 if pos else 0.0, "net_delta_pct": 0.0},
        }
        if sleeve_name == "spot_perp_paper":
            payload["hlp_reserve_usd"] = float(hlp_reserve_usd) if hlp_reserve_usd is not None else equity_usd * 0.10
            payload["blended_portfolio_apr_pct"] = blended_portfolio_apr_pct
        if sleeve_name == "boros_paper":
            payload["collateral_used_usd"] = equity_usd * 0.5 if pos else 0.0
            payload["gross_leverage"] = 1.0 if pos else 0.0
            payload["ticks_count"] = len(tick_returns or ())
        if sleeve_name == "micro_alpha_paper":
            payload["gross_notional_usd"] = equity_usd * 0.5 if pos else 0.0
            payload["gross_leverage"] = 0.5 if pos else 0.0
            payload["ticks_count"] = len(tick_returns or ())
        payload.update(extra_state)
        state_path = write_state_json(sleeve_dir / "state.json", payload)

    if tick_returns:
        rows: list[dict[str, Any]] = []
        eq = float(starting_capital_usd)
        step_ms = int(tick_dt_hours * 3_600_000)
        rows.append({"ts_ms": base_ts_ms - len(tick_returns) * step_ms, "equity_usd": eq, "dt_hours": tick_dt_hours})
        for i, ret in enumerate(tick_returns):
            eq = eq * (1.0 + float(ret))
            rows.append(
                {
                    "ts_ms": base_ts_ms - (len(tick_returns) - 1 - i) * step_ms,
                    "equity_usd": round(eq, 4),
                    "dt_hours": tick_dt_hours,
                }
            )
        pd.DataFrame(rows).to_parquet(sleeve_dir / "ticks.parquet", index=False)

    return state_path


def seed_autopilot_history(
    data_root: Path,
    *,
    n_ticks: int = 20,
    start_ts_ms: int = 1_700_000_000_000,
    dt_hours: float = 24.0,
    equity_start: float = 250_000.0,
    tick_return: float = 0.001,
    last_rebalance_ms: int | None = None,
    target_weights: dict[str, float] | None = None,
    actual_weights: dict[str, float] | None = None,
) -> Path:
    """Seed ``hl_autopilot/state.json`` and ``hl_autopilot/ticks.parquet`` across ``n_ticks`` intervals."""
    ap_dir = data_root / "hl_autopilot"
    ap_dir.mkdir(parents=True, exist_ok=True)
    step_ms = int(dt_hours * 3_600_000)
    rows: list[dict[str, Any]] = []
    eq = float(equity_start)
    for i in range(max(1, n_ticks)):
        ts = start_ts_ms + i * step_ms
        if i > 0:
            eq = eq * (1.0 + tick_return)
        rows.append(
            {
                "ts_ms": ts,
                "equity_usd": round(eq, 4),
                "net_equity_usd": round(eq, 4),
                "gross_equity_usd": round(eq, 4),
                "dt_hours": dt_hours,
            }
        )
    pd.DataFrame(rows).to_parquet(ap_dir / "ticks.parquet", index=False)
    last_ts = int(rows[-1]["ts_ms"])
    tw = dict(target_weights or {"tier0_lending_reserve": 0.35, "hlp_savings_reserve": 0.10, "spot_perp_paper": 0.55})
    aw = dict(actual_weights or tw)
    state = {
        "starting_capital_usd": equity_start,
        "gross_equity_usd": round(eq, 4),
        "equity_usd": round(eq, 4),
        "net_equity_usd": round(eq, 4),
        "gross_share_price": round(eq / equity_start, 6),
        "net_share_price": round(eq / equity_start, 6),
        "hwm_net_share_price": round(eq / equity_start, 6),
        "last_tick_ms": last_ts,
        "last_rebalance_ms": last_rebalance_ms if last_rebalance_ms is not None else last_ts,
        "target_weights": tw,
        "actual_weights": aw,
        "sleeve_allocations_usd": {k: round(eq * v, 2) for k, v in aw.items()},
        "rebalances_count": 1,
        "rebalance_reasons": [],
        "risk_telemetry": {"nav_guard_triggered": False},
    }
    return write_state_json(ap_dir / "state.json", state)


# --------------------------------------------------------------------------- Testnet Executor Helpers


def make_account_snapshot(
    *,
    equity_usd: float = 10_000.0,
    free_margin_usd: float = 9_000.0,
    positions_sz: dict[str, float] | None = None,
    open_orders: list[dict[str, Any]] | None = None,
    observed_at_ms: int = 1_700_000_000_000,
    **extra: Any,
) -> te.AccountSnapshot:
    """Build a deterministic ``AccountSnapshot`` for ``execute_rebalance_cycle`` tests."""
    return te.AccountSnapshot(
        equity_usd=equity_usd,
        free_margin_usd=free_margin_usd,
        positions_sz=dict(positions_sz or {}),
        open_orders=list(open_orders or []),
        observed_at_ms=observed_at_ms,
        **extra,
    )


def make_testnet_bbo(
    mids: dict[str, float],
    *,
    spread_bps: float = 4.0,
    observed_ms: int = 1_700_000_000_000,
) -> dict[str, tuple[float, float, int]]:
    """Build ``bbo`` map ``{coin: (bid, ask, observed_ms)}`` from coin mid prices."""
    half = (spread_bps / 2.0) / 1e4
    return {
        coin: (round(mid * (1.0 - half), 6), round(mid * (1.0 + half), 6), observed_ms)
        for coin, mid in mids.items()
    }


def make_book_depths(
    coins: Sequence[str],
    *,
    depth_usd: float = 50_000.0,
) -> dict[str, te.BookDepthUSD]:
    """Build symmetric ``{coin: (bid_depth_usd, ask_depth_usd)}`` top-5 L2 depth map."""
    return {c: (depth_usd, depth_usd) for c in coins}


# --------------------------------------------------------------------------- HyperEVM Chain 999 Offline MockTransport


def _abi_uint256(value: int) -> str:
    return "0x" + hex(max(0, int(value)))[2:].rjust(64, "0")


def _abi_address(addr: str) -> str:
    clean = addr.lower().removeprefix("0x")
    return "0x" + clean.rjust(64, "0")


def _encode_sqrt_price_x96(price_1_per_0: float, *, dec0: int, dec1: int) -> int:
    raw_ratio = price_1_per_0 / (10.0 ** (dec0 - dec1))
    return int(math.sqrt(max(raw_ratio, 1e-18)) * float(1 << 96))


def make_hyperevm_rpc_client(
    *,
    block_number: int = 123_456,
    gas_price_wei: int = 100_000_000,
    l1_block_number: int = 999_000,
    usdt0_per_usdc: float = 1.0,
    pool_prices: dict[str, float] | None = None,
    pool_liquidity: int = 5 * 10**18,
    perp_specs: dict[str, dict[str, Any]] | None = None,
    spot_specs: dict[str, dict[str, Any]] | None = None,
    rpc_latencies_ms: dict[str, float] | None = None,
    failing_urls: set[str] | None = None,
    error_methods: set[str] | None = None,
    hlp_apr: float = 0.12,
    hlp_tvl_usd: float = 100_000_000.0,
) -> httpx.Client:
    """Create a 100% offline ``httpx.Client`` with ``MockTransport`` for HyperEVM Chain 999 + HyperCore."""
    perps_cfg = perp_specs or {
        "BTC": {"sz_decimals": 4, "mark_px": 80_000.0, "oracle_px": 80_000.0, "funding_h": 0.000025, "oi": 1_000.0, "vol": 200_000_000.0},
        "ETH": {"sz_decimals": 3, "mark_px": 2_500.0, "oracle_px": 2_500.0, "funding_h": 0.000030, "oi": 20_000.0, "vol": 150_000_000.0},
        "SOL": {"sz_decimals": 2, "mark_px": 150.0, "oracle_px": 150.0, "funding_h": 0.000020, "oi": 200_000.0, "vol": 80_000_000.0},
        "HYPE": {"sz_decimals": 2, "mark_px": 20.0, "oracle_px": 20.0, "funding_h": 0.000040, "oi": 2_000_000.0, "vol": 50_000_000.0},
    }
    spots_cfg = spot_specs or {
        "HYPE": {"pair": "@107", "mid_px": 20.0, "vol": 20_000_000.0},
        "UBTC": {"pair": "@142", "mid_px": 80_000.0, "vol": 15_000_000.0},
        "UETH": {"pair": "@151", "mid_px": 2_500.0, "vol": 12_000_000.0},
    }

    perp_by_idx: dict[int, tuple[str, dict[str, Any]]] = {}
    universe_list: list[dict[str, Any]] = []
    ctxs_list: list[dict[str, Any]] = []
    for idx, (coin, p) in enumerate(perps_cfg.items()):
        perp_by_idx[idx] = (coin, p)
        universe_list.append({"name": coin, "szDecimals": int(p.get("sz_decimals", 2)), "maxLeverage": 25})
        ctxs_list.append(
            {
                "markPx": str(p["mark_px"]),
                "midPx": str(p["mark_px"]),
                "oraclePx": str(p.get("oracle_px", p["mark_px"])),
                "funding": str(p.get("funding_h", 0.00002)),
                "premium": "0.0001",
                "openInterest": str(p.get("oi", 10_000.0)),
                "dayNtlVlm": str(p.get("vol", 10_000_000.0)),
            }
        )

    tokens_meta = [{"index": 0, "name": "USDC"}]
    spot_universe = []
    spot_ctxs = []
    for idx, (sym, sp) in enumerate(spots_cfg.items(), start=1):
        tokens_meta.append({"index": idx, "name": sym})
        spot_universe.append({"name": sp["pair"], "tokens": [idx, 0]})
        spot_ctxs.append({"coin": sp["pair"], "midPx": str(sp["mid_px"]), "markPx": str(sp["mid_px"]), "dayNtlVlm": str(sp["vol"])})

    pool_by_addr: dict[str, evm.PoolSpec] = {p.pool_address.lower(): p for p in evm.DEFAULT_HYPEREVM_POOLS}
    stable_addrs = {addr.lower() for _n, addr, _fee in evm.STABLE_PEG_POOLS}
    custom_prices = {k.lower(): v for k, v in (pool_prices or {}).items()}
    lat_map = dict(rpc_latencies_ms or {})
    fail_set = set(failing_urls or set())
    err_methods = set(error_methods or set())

    def _pool_price_and_tokens(pool: evm.PoolSpec) -> tuple[float, str, int, str, int]:
        base_addr, base_dec = evm.HYPEREVM_TOKENS[pool.base_symbol]
        quote_addr, quote_dec = evm.HYPEREVM_TOKENS[pool.quote_symbol]
        base_usd = float(perps_cfg.get(pool.core_base_perp, {}).get("mark_px", 20.0))
        quote_usd = float(perps_cfg.get(pool.core_quote_perp, {}).get("mark_px", 1.0)) if pool.core_quote_perp else 1.0
        default_px = base_usd / max(quote_usd, 1e-9)
        target_px = custom_prices.get(pool.pool_address.lower(), custom_prices.get(pool.label.lower(), default_px))
        return target_px, base_addr, base_dec, quote_addr, quote_dec

    def _handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        if url_str in lat_map and lat_map[url_str] > 0:
            # RPC latency is only measured on eth_blockNumber probes/health checks;
            # avoid multiplying sleep across dozens of eth_call pool reads.
            if not isinstance(body, dict) or body.get("method") in (None, "eth_blockNumber"):
                time.sleep(lat_map[url_str] / 1000.0)
        if url_str in fail_set:
            return httpx.Response(503, json={"error": "simulated_rpc_unavailable"})

        # HyperCore Info API POSTs
        if isinstance(body, dict) and "type" in body:
            req_type = body.get("type")
            if req_type == "metaAndAssetCtxs":
                return httpx.Response(200, json=[{"universe": universe_list}, ctxs_list])
            if req_type == "spotMetaAndAssetCtxs":
                return httpx.Response(200, json=[{"tokens": tokens_meta, "universe": spot_universe}, spot_ctxs])
            if req_type == "vaultDetails":
                return httpx.Response(
                    200,
                    json={
                        "name": "Hyperliquidity Provider (HLP)",
                        "apr": hlp_apr,
                        "portfolio": [["allTime", {"accountValueHistory": [[1_700_000_000_000, str(hlp_tvl_usd)]]}]],
                        "relationship": {"data": {"childAddresses": []}},
                    },
                )
            if req_type == "clearinghouseState":
                return httpx.Response(
                    200,
                    json={
                        "marginSummary": {
                            "accountValue": str(hlp_tvl_usd),
                            "totalNtlPos": "25000000",
                            "totalMarginUsed": "10000000",
                        },
                        "assetPositions": [],
                    },
                )
            return httpx.Response(200, json={})

        # HyperEVM JSON-RPC POSTs
        method = str(body.get("method") or "")
        rpc_id = body.get("id", 1)
        if method in err_methods:
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32000, "message": "mock_error"}})
        if method == "eth_chainId":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": rpc_id, "result": hex(999)})
        if method == "eth_blockNumber":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": rpc_id, "result": hex(block_number)})
        if method == "eth_gasPrice":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": rpc_id, "result": hex(gas_price_wei)})
        if method == "eth_call":
            call_obj = (body.get("params") or [{}])[0]
            to_addr = str(call_obj.get("to") or "").lower()
            data_hex = str(call_obj.get("data") or "0x").lower()

            if to_addr == evm.PRECOMPILE_L1_BLOCK.lower():
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": rpc_id, "result": _abi_uint256(l1_block_number)})
            if to_addr in (evm.PRECOMPILE_MARK_PX.lower(), evm.PRECOMPILE_ORACLE_PX.lower()):
                idx = int(data_hex, 16) if len(data_hex) > 2 else 0
                if idx in perp_by_idx:
                    _coin, p = perp_by_idx[idx]
                    sz_dec = int(p.get("sz_decimals", 2))
                    scale = 10.0 ** max(0, 6 - sz_dec)
                    px = float(p["mark_px"] if to_addr == evm.PRECOMPILE_MARK_PX.lower() else p.get("oracle_px", p["mark_px"]))
                    return httpx.Response(200, json={"jsonrpc": "2.0", "id": rpc_id, "result": _abi_uint256(int(round(px * scale)))})
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": rpc_id, "result": _abi_uint256(0)})

            if to_addr in stable_addrs:
                usdc_addr, usdc_dec = evm.HYPEREVM_TOKENS["USDC"]
                if data_hex.startswith(evm.SEL_TOKEN0):
                    return httpx.Response(200, json={"jsonrpc": "2.0", "id": rpc_id, "result": _abi_address(usdc_addr)})
                if data_hex.startswith(evm.SEL_LIQUIDITY):
                    return httpx.Response(200, json={"jsonrpc": "2.0", "id": rpc_id, "result": _abi_uint256(pool_liquidity)})
                if data_hex.startswith(evm.SEL_SLOT0):
                    sq = _encode_sqrt_price_x96(usdt0_per_usdc, dec0=usdc_dec, dec1=6)
                    return httpx.Response(200, json={"jsonrpc": "2.0", "id": rpc_id, "result": _abi_uint256(sq)})

            if to_addr in pool_by_addr:
                pool = pool_by_addr[to_addr]
                px, base_addr, base_dec, quote_addr, quote_dec = _pool_price_and_tokens(pool)
                if data_hex.startswith(evm.SEL_TOKEN0):
                    return httpx.Response(200, json={"jsonrpc": "2.0", "id": rpc_id, "result": _abi_address(base_addr)})
                if data_hex.startswith(evm.SEL_TOKEN1):
                    return httpx.Response(200, json={"jsonrpc": "2.0", "id": rpc_id, "result": _abi_address(quote_addr)})
                if data_hex.startswith(evm.SEL_LIQUIDITY):
                    return httpx.Response(200, json={"jsonrpc": "2.0", "id": rpc_id, "result": _abi_uint256(pool_liquidity)})
                if data_hex.startswith(evm.SEL_SLOT0):
                    sq = _encode_sqrt_price_x96(px, dec0=base_dec, dec1=quote_dec)
                    return httpx.Response(200, json={"jsonrpc": "2.0", "id": rpc_id, "result": _abi_uint256(sq)})

            return httpx.Response(200, json={"jsonrpc": "2.0", "id": rpc_id, "result": "0x"})

        return httpx.Response(200, json={"jsonrpc": "2.0", "id": rpc_id, "result": None})

    return httpx.Client(transport=httpx.MockTransport(_handler), timeout=5.0)


# --------------------------------------------------------------------------- Security Invariant Assertions


def assert_testnet_hard_pinned() -> None:
    """Assert all Hyperliquid Testnet hard-pinning & execution safety invariants hold."""
    assert te.TESTNET_API_URL == "https://api.hyperliquid-testnet.xyz"
    assert te.TESTNET_INFO_URL == "https://api.hyperliquid-testnet.xyz/info"

    # SubAccountRegistry rejects mainnet URL, invalid EVM addresses, and duplicate addresses across sleeves
    valid_addr_1 = "0x1111111111111111111111111111111111111111"
    valid_addr_2 = "0x2222222222222222222222222222222222222222"
    reg = te.SubAccountRegistry({"stat_arb": valid_addr_1, "spot_perp": valid_addr_2})
    assert reg.api_url == te.TESTNET_API_URL

    for bad_kwargs in (
        {"sleeve_addresses": {"stat_arb": valid_addr_1}, "api_url": "https://api.hyperliquid.xyz"},
        {"sleeve_addresses": {"stat_arb": "not_an_evm_addr"}, "api_url": te.TESTNET_API_URL},
        {"sleeve_addresses": {"s1": valid_addr_1, "s2": valid_addr_1.upper()}, "api_url": te.TESTNET_API_URL},
    ):
        try:
            te.SubAccountRegistry(**bad_kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"SubAccountRegistry failed to reject invalid config: {bad_kwargs}")

    # Mainnet micro-execution opt-in guard must fail closed when unset
    prev_opt_in = os.environ.pop("HL_ALLOW_MAINNET_MICRO_EXECUTION", None)
    try:
        try:
            require_mainnet_execution_opt_in()
        except MicroExecutionError:
            pass
        else:
            raise AssertionError("require_mainnet_execution_opt_in() did not fail closed")
    finally:
        if prev_opt_in is not None:
            os.environ["HL_ALLOW_MAINNET_MICRO_EXECUTION"] = prev_opt_in

    # Scheduler keeps HL_ENABLE_TESTNET_EXECUTION=false by default and run_hl_mm_testnet defaults execute_testnet=False
    prev_exec = os.environ.pop("HL_ENABLE_TESTNET_EXECUTION", None)
    try:
        specs = {j.name: j for j in sched.build_job_specs()}
        assert "testnet_executor" in specs
        enabled, reason = specs["testnet_executor"].is_enabled()
        assert enabled is False, f"testnet_executor must be disabled by default, got enabled={enabled} ({reason})"
    finally:
        if prev_exec is not None:
            os.environ["HL_ENABLE_TESTNET_EXECUTION"] = prev_exec

    mm_mod = load_script_module("run_hl_mm_testnet")
    mm_sig = inspect.signature(mm_mod.main)
    exec_param = mm_sig.parameters["execute_testnet"]
    assert getattr(exec_param.default, "default", exec_param.default) is False


def assert_no_secrets_in_text(text: str) -> None:
    """Assert that serialized text/reports/logs contain zero raw secrets, private keys, or bot tokens."""
    for label, pattern in _SECRET_PATTERNS:
        match = pattern.search(text)
        assert match is None, f"Potential secret ({label}) leaked in output: {match.group(0)[:12]}..."


def assert_circuit_breaker_latches(data_root: Path, *, now_ms: int = 1_700_000_000_000) -> None:
    """Verify circuit breaker latches manual-ack halts, clears on ack, and fails closed on corrupt state."""
    probe_root = data_root / "_cb_probe"
    risk_latest = probe_root / "hl_testnet_risk" / "latest.json"

    # 1. Trigger drawdown kill switch -> severity="halted", manual_ack_required=True
    write_state_json(risk_latest, {"drawdown_pct": 12.0, "kill_switch_drawdown_pct": 10.0})
    res1 = cb.evaluate_global_circuit_breaker(probe_root, now_ms=now_ms)
    assert res1["severity"] == "halted"
    assert res1["manual_ack_required"] is True
    halted, reason = cb.is_entries_halted(probe_root, now_ms=now_ms + 1_000)
    assert halted is True and reason

    # 2. Risk returns to normal -> halt MUST stay latched until clear_circuit_breaker
    write_state_json(risk_latest, {"drawdown_pct": 0.0, "kill_switch_drawdown_pct": 10.0})
    res2 = cb.evaluate_global_circuit_breaker(probe_root, now_ms=now_ms + 60_000)
    assert res2["severity"] == "halted"
    halted_after, _ = cb.is_entries_halted(probe_root, now_ms=now_ms + 61_000)
    assert halted_after is True

    # 3. Manual ack clears the latch
    cb.clear_circuit_breaker(probe_root, reason="e2e_test_ack", now_ms=now_ms + 120_000)
    halted_cleared, _ = cb.is_entries_halted(probe_root, now_ms=now_ms + 121_000)
    assert halted_cleared is False

    # 4. Corrupt circuit_breaker.json fails closed
    cb_path = probe_root / "circuit_breaker.json"
    cb_path.write_text("{corrupt-json", encoding="utf-8")
    halted_corrupt, corrupt_reason = cb.is_entries_halted(probe_root, now_ms=now_ms + 122_000)
    assert halted_corrupt is True
    assert corrupt_reason == "corrupt_circuit_breaker_state"
